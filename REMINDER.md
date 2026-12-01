## Para testar
- Branch `agent-bricks`, mudanças ainda não validadas no workspace

#### 1. Prompt Registry no `setup`
- Rodar a última célula: "Registrando prompt"
- Conferir no Catalog Explorer: `<catalog>.demo_agents.demo_prompt`, versão 1 com alias `production`
- `CATALOG` do `setup` está como `demo_catalog`; o agente usa `perdomo_demos_workspace_catalog`
- Requer `CREATE FUNCTION`, `EXECUTE` e `MANAGE` no schema

#### 2. Associação do prompt no `evaluation`
- Rodar até a célula "Avaliação": `load_prompt(PROMPT_URI)` dentro da run
- Conferir na run e em Agent Versions (`demo-agent-v1`) se a versão do prompt aparece ligada
- Conferir se a run mostra o `eval_dataset` além do "Unnamed dataset"

#### 3. Novo deploy do agente
- Seguir `SETUP_AGENT.md`, seção "Criando nova versão customizada"
- Antes: id da sala Genie e confirmar o nome do MCP do Slack (`agentbricks tools list --kind mcp`)
- Etapa 2 altera `demo-agent/agent/agent.py` e cria `agent/eval.py` (fora do git)
- Deploy com `--allow-user-scope-update` e autorizar os novos escopos no navegador
- Depois: atualizar `set_active_model` para `demo-agent-v2` no `evaluation` e rodar as avaliações

#### Pendências
- Traces no Unity Catalog: criar experimento ligado ao UC + `agentbricks tracing bind` + deploy
- Visualização da review queue: formato do trace do agente não é parseado pela UI

Excalidraw para apresentar: Fluxo de Avaliação - Pergunta Expectativa Resposta.excalidraw
