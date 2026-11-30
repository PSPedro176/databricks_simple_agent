## Agente com Agent Bricks CLI
- Cria a subpasta `demo-agent/` com um agente que usa as duas funções criadas no `setup`
- Tools executadas com a identidade do usuário (OBO): nenhuma permissão de tabela é dada ao app
- Pré-requisitos: `setup` executado, `uv` instalado, Python 3.12
- Agent Bricks CLI está em Beta
- Rode os comandos a partir desta pasta e troque `<perfil>` pelo seu perfil do Databricks CLI

#### 1. Instalação e login
```bash
uv tool install databricks-agentbricks
agentbricks --version   # >= 0.6.0, necessário para --auth user em uc-function
agentbricks login --profile <perfil>
```

#### 2. Criação do projeto
```bash
agentbricks init --framework openai --name demo-agent --profile <perfil> demo-agent
cd demo-agent
```

#### 3. Tools
```bash
agentbricks tools add uc-function demo_catalog.demo_agents.get_customer_by_email --auth user
agentbricks tools add uc-function demo_catalog.demo_agents.get_billing_and_subs --auth user
```

#### 4. Teste local (opcional)
```bash
agentbricks dev
```

#### 5. Deploy
```bash
agentbricks deploy demo-agent
agentbricks deployments get agent-bricks-demo-agent
```
- Interface de chat disponível na URL do app
- No primeiro acesso, o usuário autoriza o app no navegador
- Traces em `/Shared/agentbricks_traces/`
- Se o app já existia sem OBO: `agentbricks deploy demo-agent --allow-user-scope-update`

# Criando nova versão customizada
- Adiciona Genie e Slack ao agente, carrega o system prompt do Prompt Registry e otimiza prompt e modelo com o eval set
- Pré-requisito: prompt registrado com alias `production` no `setup`
- Entregável: nova versão do agente, para atualizar o `set_active_model` no `evaluation` e rodar as mesmas avaliações
- Comandos de `models` e `prompts` são experimentais

#### 1. Genie e Slack
```bash
agentbricks tools add genie-agent <space_id> --name genie_clientes --auth user   # id de 32 caracteres da sala Genie
agentbricks tools list --kind mcp                                    # confirma o nome do MCP do Slack
agentbricks tools add mcp system.ai.slack --name slack --auth user
```

#### 2. Prompt e evals no código
- Sugestão: Claude Code com Claude Opus 5.5, a partir da pasta `demo-agent/`
```text
Neste projeto Agent Bricks, leia AGENTS.md, AGENTKIT_CONTRACT.md e
.agents/skills/agent-bricks-workflow/references/model-upgrades.md, e faça apenas:
1. Em agent/agent.py, troque o `instructions=` fixo por
   mlflow.genai.load_prompt("prompts:/demo_catalog.demo_agents.demo_prompt@production").format().
2. Crie agent/eval.py para `agentbricks experimental models upgrade`, com:
   - predict(inputs): síncrono, roda run_agent com inputs["question"] via asyncio.run e retorna o final_output;
     ative mlflow.openai.autolog()
   - TRAIN e VAL: registros {"inputs", "expectations"} do dataset UC demo_catalog.demo_agents.eval_dataset (70/30)
   - SCORERS: [Correctness(), RelevanceToQuery(), Safety()]
Não altere outros arquivos nem faça deploy. Valide importando agent.eval e rodando predict em 1 registro.
```

#### 3. Deploy da nova versão
```bash
agentbricks experimental models bind demo_catalog.demo_agents.agent_llm --default system.ai.claude-sonnet-5-5
agentbricks experimental prompts bind demo_catalog.demo_agents.demo_prompt
agentbricks dev                                                # teste local (opcional)
agentbricks deploy demo-agent --allow-user-scope-update        # novas tools OBO pedem novos escopos
agentbricks deployments get agent-bricks-demo-agent
```
- Atualiza o app existente com Genie, Slack, prompt do registry e model service
- No próximo acesso, o usuário autoriza os novos escopos no navegador

#### 4. Otimização de prompt e modelo
```bash
agentbricks experimental models list   # modelos candidatos
agentbricks experimental models upgrade -c glm-5-3,gemini-3-8-flash \
  --predict agent.eval:predict --train-data agent.eval:TRAIN --val-data agent.eval:VAL --scorer agent.eval:SCORERS
```
- Roda como job serverless e pode levar horas; `--run-on local` roda na máquina
- Sem `-c`, otimiza só o prompt; `--models-only`, só o modelo

#### 5. Resultados
```bash
agentbricks experimental models status
```
- MLflow: experimento `/Shared/agentbricks_traces/<agente>-model-upgrades`, run `model-upgrade-<id>` com parâmetros e recomendação

#### 6. Aplicar a nova versão (opcional)
```bash
agentbricks experimental models apply      # troca modelo e alias do prompt, sem novo deploy
agentbricks experimental models rollback   # desfaz
```
- No `evaluation`, atualize `set_active_model` (ex.: `demo-agent-v2`) e rode as avaliações

#### Permissões
- Usuário final: `USE CATALOG`, `USE SCHEMA`, `EXECUTE` nas funções e `SELECT` nas tabelas
- App: o deploy concede apenas o necessário para modelo, tracing e memória

#### Obs
- Modelo padrão: `system.ai.claude-sonnet-5-5` via Unity Gateway, chamado com a identidade do app
- Chamada via API: use token OAuth do usuário (PAT não funciona), o usuário precisa de `CAN USE` no app
```bash
agentbricks --profile <perfil> endpoint invoke agent-bricks-demo-agent --path /api/invocations \
  --json "{\"id\": \"$(uuidgen)\", \"session_id\": \"$(uuidgen)\", \"input\": [{\"role\": \"user\", \"content\": \"What is the full address of john21@example.net?\"}]}"
```
- System prompt padrão é genérico: `instructions=` em `demo-agent/agent/agent.py`
