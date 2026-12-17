# Artigo — OpenEDA

Repositório dos experimentos da arquitetura **OpenEDA** para o artigo submetido à *Future Generation Computer Systems (FGCS)*.

## Avaliação experimental em CASAS ADL with Errors (`experiments`)

- Documentação do projeto: [experiments/README.md](experiments/README.md)
- Índice consolidado de resultados e mapeamento de execuções: [experiments/results/README.md](experiments/results/README.md)

Checkpoint atual (Gemini 2.5 Flash-Lite, protocolo `har-actions-direct-v3`):
- Comparação arquitetural (`Naive`, `ContextAgent`, `openCHA`, `OpenEDA`) em `development` (20 episódios) e `final` (200 episódios);
- Baselines convencionais offline (`Determinístico`, `Naive Bayes`, `Markov Model`);
- Estudo de ablação do processamento especializado (`OpenEDA` vs. `OpenEDA-NoSP`);
- Avaliação do mecanismo complementar de CEP (`OpenEDA-NoCEP` vs. `OpenEDA-CEP`).

## Fontes compartilhadas

`ContextAgent/`, `opencha/` e `openeda/` mantêm os códigos-base utilizados pelos adaptadores experimentais. O arquivo `.env` permanece apenas na raiz local e é ignorado pelo Git.
