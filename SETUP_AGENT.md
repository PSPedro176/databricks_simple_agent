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
