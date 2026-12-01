## Agente com Agent Bricks CLI
- Cria a subpasta `demo-agent/` com um agente que usa as funções criadas no `setup`, uma sala Genie e o Slack
- System prompt carregado do Prompt Registry (`demo_prompt@production`, registrado no `setup`)
- Tools executadas com a identidade do usuário (OBO): nenhuma permissão de tabela é dada ao app
- Pré-requisitos: `setup` executado (incluindo a célula "Registrando prompt"), `uv` instalado, Python 3.12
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
agentbricks tools add uc-function perdomo_demos_workspace_catalog.demo_agents.get_customer_by_email --auth user
agentbricks tools add uc-function perdomo_demos_workspace_catalog.demo_agents.get_billing_and_subs --auth user
```

#### 4. Prompt do Prompt Registry
- Rodar no terminal:
```bash
agentbricks experimental prompts bind perdomo_demos_workspace_catalog.demo_agents.demo_prompt   # dá ao app acesso ao prompt
echo 'MLFLOW_REGISTRY_URI="databricks-uc"' >> .env   # no `agentbricks dev`, busca o prompt no UC e não no MLflow local
```
- Pedir para Pi com Haiku 5.5:
```
- Em `agent/agent.py`, troque o `instructions=` fixo por:
- E adicione `import mlflow` no topo do arquivo
```python
instructions=mlflow.genai.load_prompt(
    "prompts:/perdomo_demos_workspace_catalog.demo_agents.demo_prompt@production"
).format(),
```

#### 5. Teste local (opcional)
```bash
agentbricks dev
```
- Slack: autorize sua conta em `https://<workspace>/mcp-service-login?name=system.ai.slack`

#### 6. Deploy
```bash
agentbricks deploy demo-agent
agentbricks deployments get agent-bricks-demo-agent
```
#### 7. Customização (pode ser necessário limpar cache do navegador)
```
agentbricks tools add genie-agent <space_id> --name genie_clientes --auth user   # id de 32 caracteres da sala Genie
agentbricks tools list --kind mcp                                               # confirma o nome do MCP do Slack
agentbricks tools add mcp system.ai.slack --name slack --auth user
agentbricks deploy demo-agent --allow-user-scope-update
```

#### 8. Limpeza
```bash
agentbricks deployments delete agent-bricks-demo-agent --delete-source   # remove o app e o código no workspace
```

## Informações
- Interface de chat disponível na URL do app
- No primeiro acesso, o usuário autoriza o app no navegador; se novos escopos não forem pedidos, limpe os cookies do app
- Traces em `/Shared/agentbricks_traces/`
- Se o app já existia: `agentbricks deploy demo-agent --allow-user-scope-update`
- O deploy espelha a pasta local no workspace: não coloque `demo-agent/` em `.gitignore` do repositório pai

#### Permissões
- Usuário final: `USE CATALOG`, `USE SCHEMA`, `EXECUTE` nas funções, `SELECT` nas tabelas, acesso à sala Genie e `EXECUTE` em `system.ai.slack`
- App: o deploy concede apenas o necessário para modelo, prompt, tracing e memória

#### Obs
- Modelo: `system.ai.claude-sonnet-5-5` via Unity Gateway, chamado com a identidade do app (modelo padrão do template)
- Chamada via API: use token OAuth do usuário (PAT não funciona), o usuário precisa de `CAN USE` no app
```bash
agentbricks --profile <perfil> endpoint invoke agent-bricks-demo-agent --path /api/invocations \
  --json "{\"id\": \"$(uuidgen)\", \"session_id\": \"$(uuidgen)\", \"input\": {\"messages\": [{\"role\": \"user\", \"content\": \"What is the full address of john21@example.net?\"}]}}"
```
