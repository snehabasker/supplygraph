{{- define "supplygraph.fullname" -}}
{{- if contains .Chart.Name .Release.Name }}{{ .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}{{ printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" }}{{ end }}
{{- end }}

{{- define "supplygraph.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end }}

{{- define "supplygraph.selector" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "supplygraph.image" -}}
{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end }}

{{- define "supplygraph.claim" -}}
{{ .Values.persistence.existingClaim | default (printf "%s-data" (include "supplygraph.fullname" .)) }}
{{- end }}

{{- define "supplygraph.tokenSecret" -}}
{{ .Values.api.token.existingSecret | default (printf "%s-api-token" (include "supplygraph.fullname" .)) }}
{{- end }}

{{- define "supplygraph.hasToken" -}}
{{- if or .Values.api.token.value .Values.api.token.existingSecret }}true{{ end }}
{{- end }}

{{/* Environment shared by the server and the pipeline. */}}
{{- define "supplygraph.env" -}}
- name: SUPPLYGRAPH_DATA_DIR
  value: /data
- name: SUPPLYGRAPH_ACTIONS_LOG
  value: /data/actions/events.jsonl
- name: SUPPLYGRAPH_LLM_MODEL
  value: {{ .Values.config.llmModel | quote }}
{{- with .Values.config.opensanctionsUrl }}
- name: OPENSANCTIONS_URL
  value: {{ . | quote }}
{{- end }}
{{- with include "supplygraph.neo4jUri" . }}
- name: NEO4J_URI
  value: {{ . | quote }}
- name: NEO4J_USER
  value: {{ $.Values.neo4j.user | quote }}
{{- end }}
{{- if .Values.neo4j.bundled.enabled }}
- name: NEO4J_PASSWORD
  valueFrom:
    secretKeyRef:
      name: {{ include "supplygraph.neo4jSecret" . }}
      key: password
{{- end }}
{{- with include "supplygraph.brokerUrl" . }}
- name: CELERY_BROKER_URL
  value: {{ . | quote }}
{{- end }}
{{- end }}

{{- define "supplygraph.envFrom" -}}
{{- if or .Values.secrets.existingSecret .Values.secrets.values }}
envFrom:
  - secretRef:
      name: {{ .Values.secrets.existingSecret | default (printf "%s-env" (include "supplygraph.fullname" .)) }}
{{- end }}
{{- end }}

{{/* Background jobs (docs/adr/0022): a broker URL means the worker runs and the API queues
     `resolve` after match decisions. */}}
{{- define "supplygraph.brokerUrl" -}}
{{- if .Values.redis.enabled }}redis://{{ include "supplygraph.fullname" . }}-redis:{{ .Values.redis.port }}/0
{{- else }}{{ .Values.redis.externalUrl }}{{ end }}
{{- end }}

{{- define "supplygraph.workerOn" -}}
{{- if and .Values.worker.enabled (include "supplygraph.brokerUrl" .) }}true{{ end }}
{{- end }}

{{/* Neo4j: the bundled StatefulSet, or an existing instance at neo4j.uri. */}}
{{- define "supplygraph.neo4jUri" -}}
{{- if .Values.neo4j.bundled.enabled }}bolt://{{ include "supplygraph.fullname" . }}-neo4j:7687
{{- else }}{{ .Values.neo4j.uri }}{{ end }}
{{- end }}

{{- define "supplygraph.neo4jSecret" -}}
{{ .Values.neo4j.bundled.auth.existingSecret | default (printf "%s-neo4j" (include "supplygraph.fullname" .)) }}
{{- end }}

{{/* Same node as the API pod: the data volume is ReadWriteOnce. */}}
{{- define "supplygraph.apiAffinity" -}}
podAffinity:
  requiredDuringSchedulingIgnoredDuringExecution:
    - labelSelector:
        matchLabels:
          {{- include "supplygraph.selector" . | nindent 10 }}
          app.kubernetes.io/component: api
      topologyKey: kubernetes.io/hostname
{{- end }}
