# IBM DOORS Next requirements

SupplyGraph reads requirements from IBM Engineering Requirements Management DOORS Next over
OSLC RM and links each one to the watchlist companies it names. Design:
[ADR 0019](adr/0019-doors-next-requirements-over-oslc.md); types: [ontology](ontology.md).

## Setup

In `.env` (never commit it):

```ini
DOORS_URL=https://elm.example.com:9443/rm      # the RM application root
DOORS_PROJECT=Battery Management System        # project area title, as DOORS Next shows it
DOORS_AUTH=form                                # form (Jazz j_security_check) | basic | none
DOORS_USER=svc-supplygraph
DOORS_PASSWORD=...
# DOORS_CONFIGURATION=https://elm.example.com:9443/gc/configuration/42   # optional
```

Use a read-only functional user. Credentials are only sent over https (localhost excepted).

```bash
supplygraph ingest-doors              # -> data/raw/doors/requirements.jsonl + manifest.json
supplygraph build                     # requirements + company_requirements tables
supplygraph check                     # requirement checks included
supplygraph load-graph                # Requirement nodes, REFERENCED_IN links
```

`manifest.json` records the server, project, service provider, query base and configuration
used, so a snapshot can be traced to its source.

## First run against a real server

The client is tested against a fake Jazz server, not a live DOORS Next. On the first run,
check:

1. **Auth.** If you get "wants a login", switch `DOORS_AUTH` between `form` and `basic`. If
   your server only accepts OAuth 1.0a consumers, this client cannot log in yet.
2. **Project.** A wrong `DOORS_PROJECT` lists the available titles.
3. **Query base.** `manifest.json` shows which query capability was picked (the one returning
   `oslc_rm:Requirement` is preferred).
4. **Content.** Spot-check a few rows in `requirements.jsonl` against DOORS Next: title, text
   (XHTML flattened to plain text), modified date, `tracked_by` work items.
5. **Links.** `SELECT * FROM company_requirements` after `build`; read the matched names.

## Impact queries (Neo4j)

Requirements that name a company exposed to sanctions through ownership:

```cypher
MATCH (s:SanctionedEntity)<-[:SANCTIONED_AS]-(:Company)<-[:OWNED_BY*0..3]-(c:Company)
      -[:REFERENCED_IN]->(q:Requirement)
RETURN q.identifier, q.title, c.legal_name, q.tracked_by
```

Requirements touched by a supplier disruption (company risk from recent news):

```cypher
MATCH (c:Company)-[:REFERENCED_IN]->(q:Requirement)
WHERE c.risk_score > 0.2
RETURN c.legal_name, c.risk_score, q.identifier, q.title ORDER BY c.risk_score DESC
```

## Matching rules

A requirement links to a company when a normalized watchlist name (legal forms stripped, as in
entity resolution) appears in its title or text as whole tokens. The longest name wins ("Samsung
SDI", not "Samsung"); a name shared by several companies resolves to the group parent or is
skipped. Only watchlist companies are matched, as for news. A `REFERENCED_IN` link means the
requirement names the company, not that the company supplies anything.
