"""Pipeline steps shared by the CLI and Dagster assets: one implementation, two entry points."""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from supplygraph import graph, quality, warehouse
from supplygraph.config import Settings
from supplygraph.ingest import gleif, opensanctions


def ingest_gleif(
    settings: Settings, seeds: Path, children: int = 25, max_seeds: int | None = None
) -> gleif.CrawlResult:
    leis = gleif.read_seed_leis(seeds)[:max_seeds]
    with gleif.GleifClient(settings.gleif_base_url, settings.user_agent) as client:
        result = gleif.crawl(client, leis, children_limit=children)
    gleif.write_crawl(result, settings.gleif_dir)
    # The seeds are the companies the user cares about: they go on the news watchlist.
    (settings.gleif_dir / "seeds.json").write_text(json.dumps(leis), encoding="utf-8")
    return result


def ingest_filings(settings: Settings, filers_csv: Path) -> list:
    from supplygraph.ingest import sec

    filers = sec.read_filers(filers_csv)
    with sec.SecClient(sec.check_user_agent(settings.sec_user_agent)) as client:
        return sec.ingest_filings(client, filers, settings.sec_dir)


def ingest_training_filings(settings: Settings, filers_csv: Path, eval_dir: Path) -> list:
    """Annual reports of the trained extractor's training filers, into sec_train_dir. Refuses
    any filer that is also in the gold set (eval_dir), so the test set cannot leak."""
    from supplygraph.extract.evaluate import load_eval_set
    from supplygraph.extract.training import assert_disjoint, read_training_filers
    from supplygraph.ingest import sec

    filers = read_training_filers(filers_csv)
    _, items, gold = load_eval_set(eval_dir)
    assert_disjoint([f.cik for f in filers],
                    {ctx.cik for ctx, _ in items} | {g.filer_cik for g in gold})
    with sec.SecClient(sec.check_user_agent(settings.sec_user_agent)) as client:
        return sec.ingest_filings(client, filers, settings.sec_train_dir)


def ingest_gleif_rr(settings: Settings) -> dict:
    """GLEIF relationship-record golden copy, for the KG-embedding benchmark."""
    from supplygraph.kge import data

    path, published = data.download_rr_golden_copy(settings.gleif_rr_dir, settings.user_agent)
    triples = data.read_rr_triples(path)
    return {"file": path.name, "published": published, "active_lei_triples": len(triples)}


def evaluate_kge(settings: Settings, models: tuple[str, ...] = ("complex", "distmult"),
                 cfg_overrides: dict | None = None, seed: int = 0) -> dict:
    """Link prediction on the GLEIF relationship graph: baselines, then each embedding model;
    filtered tail ranking on valid and test. Hyperparameters are chosen on valid only."""
    from collections import Counter

    from supplygraph.kge import data

    path = data.latest_rr_file(settings.gleif_rr_dir)
    triples = data.read_rr_triples(path)
    ds = data.split(triples, seed=seed)
    report: dict = {
        "file": path.name, "seed": seed,
        "data": {**ds.summary(), "by_relation": dict(sorted(Counter(r for _, r, _ in triples)
                                                             .items()))},
        "systems": {},
    }
    for name, fn in data.BASELINES.items():
        test_ranks = fn(ds, ds.test)
        report["systems"][name] = {
            "valid": data.summarize_ranks(fn(ds, ds.valid)),
            "test": data.summarize_ranks(test_ranks),
            "test_by_relation": data.per_relation(ds, ds.test, test_ranks),
        }
    if models:
        from supplygraph.kge import model as kge

        for name in models:
            cfg = kge.KgeConfig(model=name, seed=seed, **(cfg_overrides or {}))
            trained, history = kge.train(ds, cfg)
            test_ranks = kge.filtered_ranks(trained, ds, ds.test)
            report["systems"][name] = {
                "valid": kge.evaluate(trained, ds, ds.valid),
                "test": data.summarize_ranks(test_ranks),
                "test_by_relation": data.per_relation(ds, ds.test, test_ranks),
                "config": kge.config_dict(cfg), "history": history,
            }
            rules = data.TwoHopRules(ds.train)
            hybrid_test = kge.filtered_ranks(trained, ds, ds.test, rules)
            report["systems"][f"{name}+rules"] = {
                "valid": data.summarize_ranks(kge.filtered_ranks(trained, ds, ds.valid, rules)),
                "test": data.summarize_ranks(hybrid_test),
                "test_by_relation": data.per_relation(ds, ds.test, hybrid_test),
            }
    return report


def make_extractor(method: str, aliases: dict[str, str], con=None):
    from supplygraph.extract import suppliers

    if method == suppliers.RULES:
        return suppliers.RuleExtractor(aliases)
    if method == suppliers.LLM:
        inner = suppliers.ClaudeExtractor(aliases)
        return suppliers.CachedClaudeExtractor(inner, con) if con is not None else inner
    raise ValueError(f"unknown extraction method {method!r}; use one of {suppliers.METHODS}")


def extract_suppliers(settings: Settings, method: str = "RULES") -> dict[str, int]:
    from supplygraph.extract import supply_chain
    from supplygraph.ingest import sec

    refs = sec.read_manifest(settings.sec_dir)
    if not refs:
        raise FileNotFoundError(f"No filings in {settings.sec_dir}; run `ingest-filings` first")
    texts = supply_chain.load_texts(settings.sec_dir, refs)
    aliases, _ = supply_chain.build_passages(refs, texts)
    with (
        warehouse.connect(settings.warehouse_path) as con,
        gleif.GleifClient(settings.gleif_base_url, settings.user_agent) as client,
    ):
        extractor = make_extractor(method.upper(), aliases, con)
        return supply_chain.run(settings.sec_dir, settings.supplier_gleif_dir, refs,
                                extractor, client)


def build_extraction_eval_set(settings: Settings, eval_dir: Path) -> int:
    from supplygraph.extract import supply_chain
    from supplygraph.extract.evaluate import write_eval_set
    from supplygraph.ingest import sec

    refs = sec.read_manifest(settings.sec_dir)
    texts = supply_chain.load_texts(settings.sec_dir, refs)
    aliases, passages = supply_chain.build_passages(refs, texts)
    contexts = {ref.cik: supply_chain.filer_context(ref) for ref in refs}
    return write_eval_set(eval_dir, aliases, contexts, passages)


def training_passages(settings: Settings) -> tuple[dict[str, str], list]:
    """(aliases, [(filer context, passage)]) over the training corpus (sec_train_dir)."""
    from supplygraph.extract import supply_chain
    from supplygraph.ingest import sec

    refs = sec.read_manifest(settings.sec_train_dir)
    if not refs:
        raise FileNotFoundError(f"No filings in {settings.sec_train_dir}; "
                                "run `ingest-training-filings` first")
    texts = supply_chain.load_texts(settings.sec_train_dir, refs)
    aliases, passages = supply_chain.build_passages(refs, texts)
    items = [(supply_chain.filer_context(ref), p) for ref in refs for p in passages[ref.cik]]
    return aliases, items


def teacher_labels_path(settings: Settings, gold: bool = False) -> Path:
    name = "gold_teacher_labels.jsonl" if gold else "teacher_labels.jsonl"
    return settings.data_dir / "train" / "extraction" / name


def label_training_set(settings: Settings, model: str, base_url: str,
                       limit: int | None = None) -> dict[str, int]:
    from supplygraph.extract.teacher import LabelCache, OllamaTeacher, label_passages

    _, items = training_passages(settings)
    if limit is not None:
        items = items[:limit]
    teacher = OllamaTeacher(model, base_url)
    try:
        counts = label_passages(teacher, LabelCache(teacher_labels_path(settings)), items)
    finally:
        teacher.close()
    return {"passages": len(items), **counts}


def train_extractor(settings: Settings, model: str, out_dir: Path, cfg=None,
                    log_metric=None):
    """Fine-tune the token classifier on teacher labels of the training filers; model
    selection on the dev filers (training.is_dev_filer)."""
    from supplygraph.extract.model import LabelledPassage, train
    from supplygraph.extract.teacher import LabelCache
    from supplygraph.extract.training import is_dev_filer

    aliases, items = training_passages(settings)
    cache = LabelCache(teacher_labels_path(settings))
    labelled = [LabelledPassage(ctx, p, rel) for ctx, p in items
                if (rel := cache.get(p.id, model)) is not None]
    if not labelled:
        raise FileNotFoundError("No teacher labels; run `label-training-set` first")
    train_items = [x for x in labelled if not is_dev_filer(x.filer.cik)]
    dev_items = [x for x in labelled if is_dev_filer(x.filer.cik)]
    return train(train_items, dev_items, aliases, out_dir, cfg, log_metric)


def evaluate_extraction(settings: Settings, eval_dir: Path, use_llm: bool = False,
                        model_dir: Path | None = None, teacher_model: str | None = None,
                        ollama_url: str | None = None) -> dict:
    from supplygraph.extract import suppliers
    from supplygraph.extract.evaluate import evaluate, load_eval_set

    aliases, _, _ = load_eval_set(eval_dir)
    systems: dict = {"rules": suppliers.RuleExtractor(aliases)}
    if model_dir is not None:
        from supplygraph.extract.model import ModelExtractor

        systems["model"] = ModelExtractor(model_dir, aliases)
    teacher = None
    if teacher_model is not None:
        from supplygraph.extract.teacher import (
            DEFAULT_OLLAMA_URL,
            LabelCache,
            OllamaTeacher,
            TeacherExtractor,
        )

        teacher = OllamaTeacher(teacher_model, ollama_url or DEFAULT_OLLAMA_URL)
        systems["teacher"] = TeacherExtractor(
            teacher, LabelCache(teacher_labels_path(settings, gold=True)), aliases)
    try:
        if not use_llm:
            return evaluate(eval_dir, systems)
        with warehouse.connect(settings.warehouse_path) as con:
            return evaluate(eval_dir, {**systems,
                                       "llm": make_extractor(suppliers.LLM, aliases, con)})
    finally:
        if teacher is not None:
            teacher.close()


def ingest_news(settings: Settings, hours: float = 24, end: datetime | None = None) -> dict:
    from supplygraph.ingest import gdelt

    with gdelt.GdeltClient(settings.user_agent) as client:
        return gdelt.ingest_news(client, end or datetime.now(UTC), hours, settings.gdelt_dir)


def ingest_doors(settings: Settings, project: str | None = None) -> dict:
    """Requirements from IBM DOORS Next over OSLC RM (DOORS_* settings in .env)."""
    from supplygraph.ingest import doors

    config = doors.DoorsConfig.from_env(project)
    with doors.DoorsClient(config, settings.user_agent) as client:
        return doors.ingest_requirements(client, settings.doors_dir)


def ingest_sanctions(settings: Settings) -> Path:
    return opensanctions.download(
        settings.opensanctions_url, settings.sanctions_csv, settings.user_agent
    )


def build(settings: Settings) -> dict[str, int]:
    with warehouse.connect(settings.warehouse_path) as con:
        return warehouse.build_all(con, settings.gleif_dir, settings.sanctions_csv,
                                   settings.sec_dir, settings.gdelt_dir, settings.actions_log,
                                   settings.doors_dir)


def resolve_entities(settings: Settings, use_llm: bool = False,
                     review_gate: str | None = None) -> dict[str, int]:
    """`review_gate`: off / local / sagemaker (default: SUPPLYGRAPH_REVIEW_GATE, else off)."""
    from supplygraph.er.resolve import resolve
    from supplygraph.er.review_gate import load_gate

    gate = load_gate(review_gate, settings.data_dir)  # fail on misconfiguration before work
    adjudicator = None
    if use_llm:
        from supplygraph.er.adjudicate import ClaudeAdjudicator

        adjudicator = ClaudeAdjudicator()
    from supplygraph.agent.actions import build_actions_table

    def run(path: Path) -> dict[str, int]:
        with warehouse.connect(path) as con:
            # Fold the action log first: a decision approved since the last build applies now.
            build_actions_table(con, settings.actions_log)
            return resolve(con, adjudicator, review_gate=gate)

    if not settings.staged_publish:
        return run(settings.warehouse_path)
    from supplygraph.publish import staged

    # The API is reading this warehouse: change a copy, then swap it in (docs/adr/0022).
    with staged(settings.warehouse_path) as stage:
        return run(stage)


def build_eval_set(settings: Settings, eval_dir: Path) -> dict[str, int]:
    from supplygraph.er.evaluate import build_eval_set as build

    with (
        warehouse.connect(settings.warehouse_path) as con,
        gleif.GleifClient(settings.gleif_base_url, settings.user_agent) as client,
    ):
        return build(con, client, eval_dir)


def evaluate_entities(settings: Settings, eval_dir: Path, use_llm: bool = False,
                      vectors: bool = False) -> dict:
    """`vectors`: add pgvector nearest-neighbour candidates (needs PGVECTOR_DSN)."""
    from contextlib import nullcontext

    from supplygraph.er.evaluate import evaluate

    adjudicator = None
    if use_llm:
        from supplygraph.er.adjudicate import ClaudeAdjudicator

        adjudicator = ClaudeAdjudicator()
    index = nullcontext()
    if vectors:
        if not settings.pgvector_dsn:
            raise ValueError("vector blocking needs PGVECTOR_DSN (see .env.example)")
        from supplygraph.er.vectors import PgVectorIndex

        index = PgVectorIndex(settings.pgvector_dsn)
    with index as vector_index, warehouse.connect(settings.warehouse_path) as con:
        return evaluate(con, eval_dir, adjudicator=adjudicator, vector_index=vector_index)


def train_review_model(settings: Settings, eval_dir: Path) -> dict:
    """Fit the learned review gate on the dev split (er/learned.py), save it under
    data/models/, and return its dev/test report."""
    from supplygraph.er.evaluate import train_review_model as train
    from supplygraph.er.review_gate import model_path

    with warehouse.connect(settings.warehouse_path) as con:
        model, report = train(con, eval_dir)
    path = model_path(settings.data_dir)
    model.save(path)
    return {"model": str(path), **report}


def package_review_model(settings: Settings, out: Path | None = None) -> Path:
    """model.tar.gz for the SageMaker endpoint (deploy/aws)."""
    from supplygraph.er.review_gate import model_path, package

    source = model_path(settings.data_dir)
    if not source.exists():
        raise ValueError(f"no review model at {source}; run `supplygraph train-review-model`")
    return package(source, out or source.with_suffix(".tar.gz"))


def index_er_vectors(settings: Settings) -> dict[str, int]:
    """Embed the warehouse's sanctions names into the pgvector index (er/vectors.py).

    Same records, normalization and embedding as `evaluate-er --vectors`, so an index built
    here is reused there (fingerprint match) instead of rebuilt. Idempotent: unchanged
    sanctions data -> no rebuild (`rebuilt` = 0).
    """
    from dataclasses import replace

    from supplygraph.er.evaluate import DEFAULT_VECTOR_K
    from supplygraph.er.matcher import Matcher, MatcherConfig
    from supplygraph.er.resolve import load_sanction_parties
    from supplygraph.er.vectors import PgVectorIndex

    if not settings.pgvector_dsn:
        raise ValueError("indexing needs PGVECTOR_DSN (see .env.example)")
    with (
        PgVectorIndex(settings.pgvector_dsn) as index,
        _read_only(settings) as con,
    ):
        sanctions = load_sanction_parties(con)
        matcher = Matcher(sanctions, replace(MatcherConfig(), vector_k=DEFAULT_VECTOR_K), index)
        return {"sanction_records": len(sanctions), "indexed_names": matcher.indexed_names,
                "rebuilt": int(index.rebuilt)}


def score_risk(settings: Settings) -> dict[str, int]:
    from supplygraph.risk import engine

    cfg = engine.RiskConfig()
    with warehouse.connect(settings.warehouse_path) as con:
        return engine.write_scores(con, engine.score(con, cfg), cfg)


def find_company(con, query: str) -> tuple[str, str]:
    """An LEI, or a name / short name ("TSMC") -> (lei, legal name). Raises if not unique."""
    from supplygraph.er.normalize import normalize
    from supplygraph.ingest.gleif import is_valid_lei

    names = dict(con.execute("SELECT lei, legal_name FROM companies").fetchall())
    if is_valid_lei(query.strip().upper()) and query.strip().upper() in names:
        lei = query.strip().upper()
        return lei, names[lei]
    target = normalize(query)
    matches = set()
    for lei, legal_name, other_names in con.execute(
        "SELECT lei, legal_name, other_names FROM companies"
    ).fetchall():
        if any(normalize(n) == target for n in [legal_name, *(other_names or "").split(";")]):
            matches.add(lei)
    if not matches and warehouse.table_exists(con, "supplier_mentions"):
        # Short names from filings: "TSMC", "Samsung".
        for lei, written in con.execute(
            "SELECT DISTINCT supplier_lei, name_as_written FROM supplier_mentions "
            "WHERE supplier_lei IS NOT NULL"
        ).fetchall():
            if normalize(written) == target:
                matches.add(lei)
    if len(matches) != 1:
        found = ", ".join(f"{names[m]} ({m})" for m in sorted(matches)) or "none"
        raise ValueError(f"{query!r} must match exactly one company; found: {found}")
    lei = matches.pop()
    return lei, names[lei]


def risk_scenario(settings: Settings, company: str, severity: float = 1.0) -> dict:
    from supplygraph.risk import engine

    with warehouse.connect(settings.warehouse_path) as con:
        lei, name = find_company(con, company)
        return {"lei": lei, "name": name, "severity": severity,
                "impacted": engine.scenario(con, lei, severity)}


def twin_scenario(settings: Settings, company: str, severity: float = 1.0, duration: int = 14,
                  recovery_days: int = 7, inventory_days: float = 10.0, days: int = 60) -> dict:
    """Day-by-day digital-twin simulation of a disruption at `company`."""
    from supplygraph.risk import engine, twin

    with warehouse.connect(settings.warehouse_path) as con:
        lei, name = find_company(con, company)
        names = engine.company_names(con)
        shock = twin.Disruption(lei, severity, 0, duration, recovery_days)
        result = twin.simulate(engine.load_edges(con), [shock], days, inventory_days)
    impacted = [dict(r, name=names.get(r["lei"])) for r in result.impacted() if r["lei"] != lei]
    return {"lei": lei, "name": name, "severity": severity, "duration": duration,
            "recovery_days": recovery_days, "inventory_days": inventory_days, "days": days,
            "impacted": impacted,
            "timeline": {r["lei"]: result.capacity[r["lei"]] for r in impacted}}


def evaluate_risk(settings: Settings) -> dict:
    from supplygraph.risk import engine, linkpred

    with warehouse.connect(settings.warehouse_path) as con:
        return {"sensitivity": engine.sensitivity(con),
                "link_prediction": linkpred.leave_one_out(linkpred.load_links(con))}


def _read_only(settings: Settings):
    if not settings.warehouse_path.exists():
        raise FileNotFoundError(f"{settings.warehouse_path} not found; run the pipeline first")
    import duckdb

    return duckdb.connect(str(settings.warehouse_path), read_only=True)


@contextmanager
def graph_reader(settings: Settings):
    """`CypherTools` over Neo4j for the agent / MCP path tools (read sessions, timeout)."""
    from neo4j import GraphDatabase

    from supplygraph.agent.cypher import CypherTools

    driver = GraphDatabase.driver(settings.neo4j_uri, auth=settings.neo4j_read_auth)
    try:
        driver.verify_connectivity()
        yield CypherTools(driver, timeout=settings.neo4j_query_timeout)
    finally:
        driver.close()


def ask(settings: Settings, question: str, allow_actions: bool = True,
        effort: str = "medium", client=None, use_graph: bool = False):
    """One agent session against the warehouse (plus the Neo4j path tools with `use_graph`).
    Proposals go to the action log, unapplied."""
    from supplygraph.agent.actions import ActionStore
    from supplygraph.agent.agent import Agent

    store = ActionStore(settings.actions_log) if allow_actions else None
    with ExitStack() as stack:
        con = stack.enter_context(_read_only(settings))
        cypher = stack.enter_context(graph_reader(settings)) if use_graph else None
        agent = Agent(con, store=store, client=client, effort=effort,
                      sessions_dir=settings.agent_sessions_dir, cypher=cypher)
        return agent.ask(question)


def serve_mcp(settings: Settings, use_graph: bool = False) -> None:
    """Serve the read-only graph tools over MCP (stdio) until the client disconnects."""
    import anyio

    from supplygraph import __version__, mcp_server
    from supplygraph.agent.tools import GraphTools

    with ExitStack() as stack:
        con = stack.enter_context(_read_only(settings))
        cypher = stack.enter_context(graph_reader(settings)) if use_graph else None
        server = mcp_server.build_server(GraphTools(con, cypher=cypher), version=__version__)
        anyio.run(mcp_server.run_stdio, server)


GRAPH_BENCH_SEEDS = (Path("seeds/companies.csv"), Path("seeds/sec_filers.csv"))


def build_graph_bench(settings: Settings, eval_dir: Path) -> dict[str, int]:
    """Generate the multi-hop question set with gold answers from the warehouse."""
    from supplygraph import graph_bench

    with _read_only(settings) as con:
        questions = graph_bench.build_questions(
            con, graph_bench.display_names(con, GRAPH_BENCH_SEEDS))
    graph_bench.write_questions(questions, eval_dir / "graph_bench" / "questions.jsonl")
    counts: dict[str, int] = {}
    for q in questions:
        counts[q["family"]] = counts.get(q["family"], 0) + 1
    return counts


def evaluate_graph_bench(settings: Settings, eval_dir: Path, k: int = 10,
                         radius: int = 2) -> dict:
    """Vector RAG vs GraphRAG vs Cypher tools on the committed questions (Neo4j must be up and
    loaded from the same warehouse). Refuses to run on stale gold."""
    from supplygraph import graph_bench

    questions = graph_bench.read_questions(eval_dir / "graph_bench" / "questions.jsonl")
    with ExitStack() as stack:
        con = stack.enter_context(_read_only(settings))
        stale = graph_bench.stale_gold(questions, con)
        if stale:
            raise ValueError(f"{len(stale)} questions have gold that no longer matches the "
                             f"warehouse (e.g. {stale[0]}); run build-graph-bench and review")
        cypher = stack.enter_context(graph_reader(settings))
        report = graph_bench.evaluate(questions, con, cypher, k=k, radius=radius)
    out = settings.data_dir / "graph_bench_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def list_actions(settings: Settings, status: str | None = None) -> list:
    from supplygraph.agent.actions import ActionStore

    actions = ActionStore(settings.actions_log).actions()
    return [a for a in actions if status is None or a.status == status]


def decide_action(settings: Settings, action_id: str, approve: bool, decided_by: str,
                  note: str | None = None):
    """A human approves or rejects a proposal. Takes effect at the next build / resolve."""
    from supplygraph.agent.actions import ActionStore

    with _read_only(settings) as con:
        return ActionStore(settings.actions_log).decide(con, action_id, approve, decided_by,
                                                        note)


def build_agent_fixture(settings: Settings, eval_dir: Path) -> dict[str, int]:
    from supplygraph.agent.evaluate import build_fixture

    with _read_only(settings) as con:
        return build_fixture(con, eval_dir / "fixture")


def _agent_eval_inputs(eval_dir: Path):
    from supplygraph.agent.evaluate import load_cases, load_fixture

    con, now = load_fixture(eval_dir / "fixture", eval_dir / "planted.json")
    return load_cases(eval_dir / "cases.jsonl"), con, now


def check_agent_eval_set(eval_dir: Path) -> dict:
    """Offline: every case's gold citations are retrievable by its oracle tool calls."""
    from supplygraph.agent.evaluate import oracle_problems

    cases, con, now = _agent_eval_inputs(eval_dir)
    with con:
        return {"cases": len(cases), "problems": oracle_problems(cases, con, now)}


def evaluate_agent(settings: Settings, eval_dir: Path, effort: str = "medium",
                   case_ids: list[str] | None = None, client=None, on_case=None,
                   judge=None) -> dict:
    import os

    from supplygraph.agent.agent import DEFAULT_MODEL, Agent
    from supplygraph.agent.evaluate import evaluate, oracle_problems

    cases, con, now = _agent_eval_inputs(eval_dir)
    if case_ids:
        unknown = set(case_ids) - {c["id"] for c in cases}
        if unknown:
            raise ValueError(f"unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in set(case_ids)]
    model = os.getenv("SUPPLYGRAPH_LLM_MODEL", DEFAULT_MODEL)
    with con:
        problems = oracle_problems(cases, con, now)
        if problems:
            raise ValueError("eval set is inconsistent with its fixture: " + "; ".join(problems))
        report = evaluate(cases, con, lambda store: Agent(
            con, store=store, client=client, model=model, effort=effort, now=now,
            sessions_dir=settings.agent_sessions_dir / "eval"), on_case=on_case,
            judge=judge, now=now)
    return {"model": model, "effort": effort, **report}


def demo_data(settings: Settings, eval_dir: Path, force: bool = False) -> dict[str, int]:
    """Write the committed fixture (a snapshot of real data, without the eval's planted rows)
    into the warehouse file. Refuses to overwrite a warehouse unless `force`."""
    from supplygraph.agent.evaluate import load_fixture

    path = settings.warehouse_path
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to replace it with demo data")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".demo-tmp")
    tmp.unlink(missing_ok=True)
    con, now = load_fixture(eval_dir / "fixture")
    counts = {}
    with con:
        literal = str(tmp.resolve()).replace("'", "''")
        con.execute(f"ATTACH '{literal}' AS demo")
        tables = [t for (t,) in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_catalog = 'memory' "
            "ORDER BY 1").fetchall()]
        for table in tables:
            con.execute(f"CREATE TABLE demo.{table} AS SELECT * FROM memory.{table}")
            counts[table] = con.execute(f"SELECT count(*) FROM demo.{table}").fetchone()[0]
        # The snapshot's scoring time, so freshness metrics tell the truth about demo data.
        con.execute("CREATE TABLE demo.risk_config AS SELECT '{}' AS config, "
                    "CAST(? AS TIMESTAMPTZ) AS scored_at", [now])
        con.execute("DETACH demo")
    tmp.replace(path)  # atomic: a running server never sees a half-written file
    return counts


def check(settings: Settings) -> list[quality.CheckResult]:
    with warehouse.connect(settings.warehouse_path) as con:
        return quality.run_checks(con)


def load_graph(settings: Settings, batch_size: int = 1000) -> dict[str, int]:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
    )
    try:
        driver.verify_connectivity()
        # Read-only: a served warehouse (Kubernetes) stays readable by the API while the graph
        # loads; a read-write connection would hold DuckDB's lock for the whole load.
        with _read_only(settings) as con:
            return graph.load_graph(con, driver, batch_size=batch_size)
    finally:
        driver.close()


def export_rdf(settings: Settings, validate_shapes: bool = True,
               check_parity: bool = True) -> dict:
    """The warehouse as RDF in `<data_dir>/rdf` (N-Triples + OWL ontology + Oxigraph store),
    SHACL-validated, with SPARQL parity against the graph-bench gold (docs/rdf.md)."""
    from supplygraph import rdf

    with _read_only(settings) as con:
        return rdf.export(con, settings.data_dir / "rdf", validate_shapes=validate_shapes,
                          check_parity=check_parity)


def sparql(settings: Settings, query: str) -> tuple[list[str], list[list[str | None]]]:
    """An ad-hoc SELECT on the Oxigraph store written by `export_rdf`."""
    from supplygraph import rdf

    store_dir = settings.data_dir / "rdf" / "oxigraph"
    if not store_dir.exists():
        raise FileNotFoundError(f"{store_dir} not found; run `supplygraph export-rdf` first")
    return rdf.sparql(rdf.open_store(store_dir), query)
