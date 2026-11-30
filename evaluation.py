# Databricks notebook source
# MAGIC %pip install -U -qqqq mlflow-skinny[databricks] databricks-sdk requests
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Avaliação do agente deployado no Agent Bricks
# MAGIC ###### Roda os scorers do driver.py contra o app `agent-bricks-demo-agent`

# COMMAND ----------

# DBTITLE 1,Bibliotecas
from uuid import uuid4

import mlflow
import pandas
import requests
from databricks.sdk import WorkspaceClient

# COMMAND ----------

# MAGIC %md
# MAGIC ### Definição centralizada de catálogos, schemas e nomes do app

# COMMAND ----------

# DBTITLE 1,Variáveis
# TODO: Atualizar
CATALOG = 'perdomo_demos_workspace_catalog'
SCHEMA = 'demo_agents'
#################

APP_NAME = 'agent-bricks-demo-agent'
TRACING_EXPERIMENT = '/Shared/agentbricks_traces/demo-agent-hfsiud'

EVAL_DATASET_VOLUME = f"/Volumes/{CATALOG}/{SCHEMA}/raw_data/eval_dataset"
EVAL_DATASET_TABLE = f"{CATALOG}.{SCHEMA}.eval_dataset"

# O experimento de tracing do app passa a ser o experimento ativo,
# para as runs de avaliação ficarem junto dos traces do agente.
mlflow.set_experiment(TRACING_EXPERIMENT)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Dataset de avaliação

# COMMAND ----------

# DBTITLE 1,Recuperando dados simulados de avaliação
eval_example = spark.read.json(EVAL_DATASET_VOLUME)
display(eval_example)

# COMMAND ----------

# DBTITLE 1,Criando um dataset de avaliação
try:
  eval_dataset = mlflow.genai.datasets.get_dataset(EVAL_DATASET_TABLE)
except Exception as e:
  eval_dataset = mlflow.genai.datasets.create_dataset(EVAL_DATASET_TABLE)
  eval_dataset.merge_records(eval_example)
  print("Added records to the evaluation dataset.")

# Preview the dataset
display(eval_dataset.to_df())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Scorers
# MAGIC ###### Mesmos avaliadores do driver.py, com guarda para listas/spans vazios

# COMMAND ----------

# DBTITLE 1,Definindo scorers
from mlflow.genai import scorers
from mlflow.genai.scorers import RelevanceToQuery, Safety, Guidelines, scorer
from mlflow.entities import Trace, Feedback, SpanType

# Opção 1: Avaliadores padrão pré-construídos
standard_scores = [Safety(), RelevanceToQuery()] # Outros: RetrievalRelevance, RetrievalGroundedness

# Opção 2: Avaliadores para diretrizes personalizadas
personalized_score_1 = Guidelines(
    guidelines="The response must be in the same language of the question.",
    name="same_language",
)
personalized_score_2 = Guidelines(
    guidelines="The question must contain an e-mail using an '@'.",
    name="has_email",
)

personalized_scores = [personalized_score_1, personalized_score_2]

# Opção 3: Buscar avaliadores definidos na interface do usuário (guarda para lista vazia)
_ui_scorers = scorers.list_scorers()
has_data = _ui_scorers[0] if _ui_scorers else None

# Opção 4: Avaliadores definidos usando funções
# O autolog do OpenAI no agente gera spans CHAT_MODEL; se não houver nenhum
# (ex.: falha antes da chamada ao modelo), a score não é calculada.
@scorer
def acceptable_response_time(trace: Trace) -> Feedback:
    llm_spans = trace.search_spans(span_type=SpanType.CHAT_MODEL)
    if not llm_spans:
        return Feedback(value=None, rationale="Nenhum span CHAT_MODEL no trace; tempo de resposta não avaliado.")

    llm_span = llm_spans[0]
    response_time = (llm_span.end_time_ns - llm_span.start_time_ns) / 1e9
    max_duration = 5.0

    if response_time <= max_duration:
        v = "yes"
        r = f"LLM response time {response_time:.2f}s is within the {max_duration}s limit."
    else:
        v = "no"
        r = f"LLM response time {response_time:.2f}s exceeds the {max_duration}s limit."

    return Feedback(value=v, rationale=r)

# Lista de scorers
agent_scorers = standard_scores + personalized_scores + [acceptable_response_time] + ([has_data] if has_data else [])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Autenticação e chamada do app
# MAGIC ###### Databricks Apps rejeita PAT; troca do token do notebook por um token OAuth com audience do app
# MAGIC ###### https://docs.databricks.com/aws/en/dev-tools/databricks-apps/connect-local.md ("From a Databricks notebook")

# COMMAND ----------

# DBTITLE 1,Token do app (token exchange)
w = WorkspaceClient()

APP_URL = w.apps.get(APP_NAME).url
app_client_id = w.apps.get(APP_NAME).oauth2_app_client_id

notebook_token = (
    dbutils.notebook.entry_point.getDbutils()
    .notebook().getContext().apiToken().get()
)

response = requests.post(
    url=f"{w.config.host}/oidc/v1/token",
    data={
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token": notebook_token,
        "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
        "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "scope": "all-apis",
        "audience": app_client_id,
    },
)
audience_token = response.json()["access_token"]

# COMMAND ----------

# DBTITLE 1,Invocando o agente
# Contrato: POST /api/invocations (README do projeto demo-agent).
# As ferramentas do app usam auth = "user" (OBO): o token enviado aqui é repassado
# e as ferramentas rodam com as permissões UC do chamador.
def invoke_app(question, session_id):
    response = requests.post(
        url=f"{APP_URL}/api/invocations",
        headers={
            "Authorization": f"Bearer {audience_token}",
            "X-Routing-Key": session_id, # sticky routing; não é autenticação nem session state
        },
        json={
            "id": str(uuid4()),
            "session_id": session_id,
            "input": {"messages": [{"role": "user", "content": question}]},
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()

# A resposta traz {"output": [...], "status": ...}; cada mensagem de texto do
# assistente tem "content" como string (itens de reasoning/tool_calls têm outro formato).
def extract_text(output):
    for msg in reversed(output or []):
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and msg["content"].strip():
            return msg["content"]
    return ""

# COMMAND ----------

# DBTITLE 1,extract_question
# Extrai a pergunta de um registro do dataset (formato de `inputs` pode variar)
def extract_question(inputs):
    if isinstance(inputs, dict):
        if isinstance(inputs.get("question"), str):
            return inputs["question"]
        if isinstance(inputs.get("content"), str):
            return inputs["content"]
        if isinstance(inputs.get("input"), list) and inputs["input"]:
            return inputs["input"][0].get("content")
        if isinstance(inputs.get("messages"), list) and inputs["messages"]:
            return inputs["messages"][0].get("content")
    return str(inputs)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Executando o agente sobre o dataset
# MAGIC ###### Uma sessão nova por pergunta; o session_id liga a resposta ao trace do app

# COMMAND ----------

# DBTITLE 1,Loop de invocações
invocations = []
for record in eval_dataset.to_df().to_dict("records"):
    question = extract_question(record.get("inputs"))

    session_id = str(uuid4()) # sessão nova por pergunta, para não misturar histórico
    result = invoke_app(question, session_id)

    invocations.append({
        "session_id": session_id,
        "question": question,
        "response": extract_text(result.get("output")),
        "status": result.get("status"),
    })

display(pandas.DataFrame(invocations))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Traces do app
# MAGIC ###### O trace de cada invocação fica no experimento de tracing do app, marcado com
# MAGIC ###### o metadata `mlflow.trace.session` = session_id (via `start_trace` no agente).
# MAGIC ###### Não dá para passar predict_fn remoto ao `mlflow.genai.evaluate`: os traces
# MAGIC ###### ficariam no experimento do app sem a tag da run de avaliação. Por isso,
# MAGIC ###### recuperamos os traces e avaliamos sobre eles, sem predict_fn.

# COMMAND ----------

# DBTITLE 1,Recuperando traces e associando ao dataset
app_exp = mlflow.get_experiment_by_name(TRACING_EXPERIMENT)
traces_df = mlflow.search_traces(
    experiment_ids=[app_exp.experiment_id], max_results=500, order_by=["timestamp_ms DESC"]
)

# Cada session_id é um UUID novo desta avaliação, então o match é exato.
traces_df["session_id"] = traces_df["trace_metadata"].apply(
    lambda m: (m or {}).get("mlflow.trace.session")
)
traces_df = traces_df[traces_df["session_id"].isin({i["session_id"] for i in invocations})]

invocations_df = pandas.DataFrame(invocations)
matched = invocations_df.merge(
    traces_df[["trace", "session_id"]], on="session_id", how="inner"
)

# Associa as expectativas do dataset à pergunta correspondente
records_df = pandas.DataFrame(
    [
        {
            "question": extract_question(r.get("inputs")),
            "expectations": r.get("expectations"),
        }
        for r in eval_dataset.to_df().to_dict("records")
    ]
)
eval_df = matched.merge(records_df, on="question", how="inner")
# Com a coluna `trace`, inputs/outputs vêm do próprio trace
eval_df = eval_df[["trace", "expectations"]]

display(eval_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Avaliação

# COMMAND ----------

# DBTITLE 1,Avaliação (sem predict_fn, sobre os traces do app)
results = mlflow.genai.evaluate(data=eval_df, scorers=agent_scorers)

# COMMAND ----------

# DBTITLE 1,Criando labeling session
session = mlflow.genai.labeling.create_labeling_session(
    name="model_session_feedback",
    assigned_users=["your.email@email.com"], # TODO: Atualizar
    label_schemas=["feedback", "nps"]
)

session.add_traces(traces_df)
