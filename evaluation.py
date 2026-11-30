# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %pip install -U -qqqq mlflow-skinny[databricks] databricks-sdk requests 'databricks-agentbricks[openai]==0.11.0'
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Avaliação do agente deployado no Agent Bricks
# MAGIC ###### Roda os scorers sobre o código do agente `demo-agent`, com traces completos

# COMMAND ----------

# DBTITLE 1,Bibliotecas
import sys
import time
from uuid import uuid4

import mlflow
import requests
from agents import Runner, set_default_openai_api, set_default_openai_client
from databricks.sdk import WorkspaceClient
from databricks_openai import AsyncDatabricksOpenAI
from databricks_openai.agents import McpServer
from mlflow.genai import scorers
from mlflow.genai.scorers import RelevanceToQuery, Safety, Correctness, Guidelines, scorer
from mlflow.genai.databricks import review_queues as rq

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
# Cópia do código do agente sincronizada pelo `agentbricks deploy`
AGENT_CODE_PATH = '/Workspace/Users/your.email@email.com/agentbricks_deployments/demo-agent' # TODO: Atualizar
TRACING_EXPERIMENT = '/Shared/agentbricks_traces/demo-agent-hfsiud'

EVAL_DATASET_VOLUME = f"/Volumes/{CATALOG}/{SCHEMA}/raw_data/eval_dataset"
EVAL_DATASET_TABLE = f"{CATALOG}.{SCHEMA}.eval_dataset"

# Modelos OSS usados como juízes, via Unity Gateway
JUDGE_GLM = "databricks:/system.ai.glm-5-3"
JUDGE_DEEPSEEK = "databricks:/system.ai.deepseek-v4-flash"

# Avaliações ficam no mesmo experimento dos traces do agente
mlflow.set_experiment(TRACING_EXPERIMENT)

# Versão do agente (aba Agent Versions do experimento)
mlflow.set_active_model(name="demo-agent-v1") # TODO: Atualizar a cada nova versão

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

# DBTITLE 1,Definindo scorers
# Opção 1: Avaliadores padrão pré-construídos
# Correctness compara a resposta com os expected_facts do dataset
standard_scores = [Safety(model=JUDGE_GLM), RelevanceToQuery(model=JUDGE_GLM), Correctness(model=JUDGE_GLM)] # Outros: RetrievalRelevance, RetrievalGroundedness

# Opção 2: Avaliadores para diretrizes personalizadas
personalized_score_1 = Guidelines(
    guidelines="The response must be in the same language of the question.",
    name="same_language",
    model=JUDGE_DEEPSEEK,
)
personalized_score_2 = Guidelines(
    guidelines="The question must contain an e-mail using an '@'.",
    name="has_email",
    model=JUDGE_DEEPSEEK,
)

personalized_scores = [personalized_score_1, personalized_score_2]

# Opção 4: Avaliadores definidos usando funções
# Tempo total da chamada ao agente, em segundos
@scorer(aggregations=["mean", "p90"])
def response_time_s(trace):
    return trace.info.execution_duration / 1000

code_scores = standard_scores + personalized_scores + [response_time_s]

# Opção 3: Buscar avaliadores registrados no experimento (UI ou .register()),
# ignorando os já definidos acima
code_names = {s.name for s in code_scores}
ui_scores = [s for s in scorers.list_scorers() if s.name not in code_names]

agent_scorers = code_scores + ui_scores

# COMMAND ----------

# DBTITLE 1,Registrando scorers no experimento
# Registra apenas os que ainda não existem no experimento
registered = {s.name for s in scorers.list_scorers()}
for s in code_scores:
    if s.name not in registered:
        s.register(name=s.name)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Agente
# MAGIC ###### O mesmo agente do app, montado no notebook: o `evaluate` recebe o agente e o dataset, e os traces incluem LLM e tools

# COMMAND ----------

# DBTITLE 1,Carregando o agente
sys.path.insert(0, AGENT_CODE_PATH)
from agent.agent import create_agent # mesmo prompt, modelo e tools do app

mlflow.openai.autolog()
set_default_openai_client(AsyncDatabricksOpenAI(use_ai_gateway=True)) # modelos system.ai via Unity Gateway
set_default_openai_api("chat_completions")

w = WorkspaceClient()

# COMMAND ----------

# DBTITLE 1,Função de avaliação
# As tools UC vêm do MCP gerenciado de funções do schema, com a identidade do notebook
async def predict_fn(question):
    async with McpServer(url=f"{w.config.host}/api/2.0/mcp/functions/{CATALOG}/{SCHEMA}", workspace_client=w) as uc_tools:
        result = await Runner.run(create_agent("eval", mcp=[uc_tools]), question)
        return result.final_output

# COMMAND ----------

# DBTITLE 1,Avaliação
results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=predict_fn,
    scorers=agent_scorers,
    model_id=mlflow.get_active_model_id(),
)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Alternativas: avaliar o app publicado
# MAGIC ###### Databricks Apps não aceita o token do notebook, por isso a troca por um token OAuth do app ([docs](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/connect-local))
# MAGIC ```python
# MAGIC app = w.apps.get(APP_NAME)
# MAGIC token = requests.post(f"{w.config.host}/oidc/v1/token", data={
# MAGIC     "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
# MAGIC     "subject_token": dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get(),
# MAGIC     "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
# MAGIC     "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
# MAGIC     "scope": "all-apis",
# MAGIC     "audience": app.oauth2_app_client_id,
# MAGIC }).json()["access_token"]
# MAGIC ```
# MAGIC ###### 1. Mais simples, traces sem as etapas do agente: uma função que chama o app para cada linha.
# MAGIC ###### Schema: as chaves de `inputs` do dataset (`question`, definida no `setup`) viram os argumentos da função, e o retorno vira `outputs`.
# MAGIC ```python
# MAGIC def predict_wrapper(question):
# MAGIC     response = requests.post(f"{app.url}/api/invocations",
# MAGIC         headers={"Authorization": f"Bearer {token}"},
# MAGIC         json={"id": str(uuid4()), "session_id": str(uuid4()),
# MAGIC               "input": {"messages": [{"role": "user", "content": question}]}})
# MAGIC     response.raise_for_status()
# MAGIC     return response.json()["output"]["output"][-1]["content"]
# MAGIC
# MAGIC results = mlflow.genai.evaluate(data=eval_dataset, predict_fn=predict_wrapper, scorers=agent_scorers)
# MAGIC ```
# MAGIC ###### 2. Traces completos do app: chama o app e depois avalia os traces que ele gravou, associados às perguntas do dataset.
# MAGIC ```python
# MAGIC def invoke_agent(question):
# MAGIC     requests.post(f"{app.url}/api/invocations",
# MAGIC         headers={"Authorization": f"Bearer {token}"},
# MAGIC         json={"id": str(uuid4()), "session_id": str(uuid4()),
# MAGIC               "input": {"messages": [{"role": "user", "content": question}]}},
# MAGIC     ).raise_for_status()
# MAGIC
# MAGIC start_ms = int(time.time() * 1000)
# MAGIC expectations = {r["inputs"]["question"]: r["expectations"] for r in eval_dataset.to_df().to_dict("records")}
# MAGIC for question in expectations:
# MAGIC     invoke_agent(question)
# MAGIC
# MAGIC # O session_id não serve como chave: com tools OBO, o app grava um hash dele no trace
# MAGIC traces = mlflow.search_traces(filter_string=f"attributes.timestamp_ms > {start_ms}", return_type="list")
# MAGIC data = []
# MAGIC for t in traces:
# MAGIC     question = next((q for q in expectations if q in (t.data.request or "")), None)
# MAGIC     if question:
# MAGIC         data.append({"trace": t, "expectations": expectations[question]})
# MAGIC
# MAGIC # O evaluate reaproveita a run ativa: registrar o dataset nela mantém a referência a ele
# MAGIC with mlflow.start_run():
# MAGIC     mlflow.log_input(eval_dataset, context="evaluation")
# MAGIC     results = mlflow.genai.evaluate(data=data, scorers=agent_scorers, model_id=mlflow.get_active_model_id())
# MAGIC ```
# MAGIC ###### 3. Reaproveitar traces existentes do experimento, sem o dataset: scorers que dependem de `expectations` (ex.: Correctness) são ignorados
# MAGIC ```python
# MAGIC traces = mlflow.search_traces(max_results=500, order_by=["timestamp_ms DESC"], return_type="list")
# MAGIC results = mlflow.genai.evaluate(data=traces, scorers=agent_scorers)
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ### Revisão humana
# MAGIC ###### Review queues (Beta): requer o preview "MLflow Review Queues" no workspace

# COMMAND ----------

# DBTITLE 1,Criando perguntas de revisão
exp_id = mlflow.get_experiment_by_name(TRACING_EXPERIMENT).experiment_id

# Reaproveita perguntas com o mesmo título, para não duplicar ao rodar de novo
existing_questions = {q.title: q for q in rq.list_review_questions(exp_id)}

feedback_question = existing_questions.get("feedback") or rq.create_review_question(
    exp_id,
    title="feedback",
    type="FEEDBACK",
    input=rq.InputPassFail(positive_label="Correta", negative_label="Incorreta"),
    instruction="A resposta está correta e usa os dados do cliente retornados pelas tools?",
    enable_comment=True,
)
nps_question = existing_questions.get("nps") or rq.create_review_question(
    exp_id,
    title="nps",
    type="FEEDBACK",
    input=rq.InputNumeric(min_value=0, max_value=10),
    instruction="De 0 a 10, quanto você recomendaria essa resposta?",
)

# COMMAND ----------

# DBTITLE 1,Criando review queue
QUEUE_NAME = "model_session_feedback"

existing_queues = {q.display_name: q for q in rq.list_review_queues(exp_id)}
queue = existing_queues.get(QUEUE_NAME) or rq.create_review_queue(
    exp_id,
    QUEUE_NAME,
    question_ids=[feedback_question.question_id, nps_question.question_id],
)

rq.add_review_queue_member(exp_id, queue.queue_id, user="your.email@email.com") # TODO: Atualizar

traces = mlflow.search_traces(run_id=results.run_id, return_type="list")
rq.add_review_queue_items(exp_id, queue.queue_id, trace_ids=[t.info.trace_id for t in traces])