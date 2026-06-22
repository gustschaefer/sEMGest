# Documentacao Tecnica do Simulador EMG — Fundamentacao Academica

## 1. Visao Geral

Este simulador implementa um pipeline completo de classificacao de gestos baseado em sinais eletromiograficos (sEMG), desde a aquisicao ate a visualizacao em tempo real com uma mao protetica 3D. Todo parametro utilizado possui fundamentacao na literatura de controle mioeeletrico de proteses.

---

## 2. Processamento de Sinais

### 2.1 Taxa de Amostragem (Sample Rate)

**Valor:** 1000 Hz (simulador) | 200 Hz (NinaPro DB5 nativo)

**Justificativa:** O sinal sEMG possui conteudo espectral util na faixa de 20-400 Hz (Mendes Jr. et al., 2023). Pelo **criterio de Nyquist**, a frequencia de amostragem deve ser no minimo o dobro da maior frequencia de interesse. Taxas de 1000 Hz ou superiores sao padroes na literatura.

> **Referencias:**
> - Phinyomark, A., Khushaba, R. N., & Scheme, E. (2018). Feature extraction and selection for myoelectric control based on wearable EMG sensors. *Sensors*, 18(5), 1615. DOI: 10.3390/s18051615
> - Merletti, R., & Farina, D. (2020). Tutorial: Surface EMG detection, conditioning and pre-processing. *Journal of Electromyography and Kinesiology*, 54, 102440. DOI: 10.1016/j.jelekin.2020.102440

### 2.2 Filtro Passa-Banda (Bandpass Filter)

**Parametros:**
| Parametro | Valor |
|-----------|-------|
| Frequencia inferior | 20 Hz |
| Frequencia superior | 400 Hz |
| Tipo | Butterworth IIR |
| Ordem | 4 (implementado como secoes de 2a ordem — SOS) |

**Justificativa:**
- **20 Hz (corte inferior):** Remove artefatos de movimento e componentes DC. Frequencias abaixo de 20 Hz sao dominadas por ruido de artefato de movimento dos eletrodos.
- **400 Hz (corte superior):** Preserva o conteudo espectral util do sEMG conforme Mendes Jr. et al. (2023), que define a faixa de informacao mioeletrica como 20-400 Hz.
- **Butterworth ordem 4:** Resposta plana na banda de passagem (sem ripple), adequado para preservar a forma do sinal EMG.
- **Formato SOS:** Secoes de segunda ordem garantem estabilidade numerica no filtro IIR.

> **Referencias:**
> - Merletti & Farina (2020), DOI: 10.1016/j.jelekin.2020.102440
> - Phinyomark et al. (2018), DOI: 10.3390/s18051615

### 2.3 Filtro Analogico do Hardware (ESP32)

O hardware proprio utiliza filtros analogicos **antes** do ADC do ESP32, eliminando a necessidade de filtragem digital no software:

| Parametro | Filtro Digital (Software) | Filtro Analogico (Hardware) |
|---|---|---|
| Topologia | Butterworth IIR (scipy) | Sallen-Key cascata LP+HP |
| Ordem | 4a ordem | 2a ordem x 2 = 4a ordem equivalente |
| Fator Q | 0,707 (maximamente plano) | 0,5 (criticamente amortecido) |
| Faixa nominal | 20 - 400 Hz | 20 - 540 Hz (medido; esperado era 500 Hz) |
| Banda efetiva -3dB | 20 - 400 Hz | **~31 - 351 Hz** (efeito do Q=0,5) |
| Rolloff | Ingreme (-24 dB/oitava) | Mais suave (~20% menos) |
| Passband | Plano (0 dB) | Leve atenuacao (-0,4 a -1,6 dB) |
| Faixa ADC | — | 0,3V - 2,7V (2,4V util, centro DC 1,5V) |
| Offset DC | — | Removido no software (subtracao da media) |

**Impacto do Q=0,5 vs Q=0,707:**

O fator de qualidade Q=0,5 (em vez do Q=0,707 padrao Butterworth) resulta em um filtro **criticamente amortecido**: a resposta nao apresenta overshoot nem ripple, mas a transicao entre banda de passagem e banda de rejeicao e mais gradual. Na pratica:

- A banda efetiva do hardware (**~31-351 Hz**) e mais estreita que a nominal (20-540 Hz) devido ao Q=0,5
- Na faixa dominante do sEMG (50-200 Hz), a diferenca e de apenas 0,4-1,3 dB — **negligivel**
- O Q=0,5 oferece melhor resposta de fase (menos distorcao temporal), o que pode ser vantajoso para features no dominio do tempo como TD4

**Configuracao no simulador:**

Quando usar dados do ESP32 (ja filtrados pelo hardware), o filtro digital deve ser **desabilitado** para evitar dupla filtragem:

```bash
python simulator/main.py --no-filter --data-path data/custom/s1/ ...
```

Para dados do NinaPro (Myo armband, sem filtro analogico externo), o filtro digital permanece **habilitado**.

### 2.4 Janelamento (Windowing)

**Parametros:**
| Parametro | Valor | Calculo |
|-----------|-------|---------|
| Comprimento da janela | 256 ms | 256 amostras a 1 kHz |
| Sobreposicao (overlap) | 75% (phi_o = 0.25) | Conforme Mendes Jr. 2023 |
| Tamanho do passo (step) | 64 ms | 256 × 0.25 = 64 amostras |
| Latencia maxima alvo | < 300 ms | Requisito de controle protetico |

**Justificativa:**
- **256 ms:** Oferece equilibrio entre acuracia de classificacao e latencia. Janelas menores que 200 ms perdem informacao discriminativa; janelas maiores que 500 ms nao melhoram significativamente a acuracia. Mendes Jr. et al. (2023) demonstraram que e possivel reduzir o comprimento da janela em 150-200 ms do ponto otimo sem perda estatisticamente significativa de acuracia.
- **75% de sobreposicao (phi_o = 0.25):** Cada nova classificacao ocorre a cada 64 ms (step size = 25% da janela). O parametro phi_o do paper representa a **fracao do passo** (k/W), nao a porcentagem de overlap. phi_o = 0.25 significa passo de 25% da janela = 75% de sobreposicao. Conforme Mendes Jr. et al. (2023), esta configuracao consistentemente produz os melhores resultados, aumentando a acuracia em 10-20% comparado com janelas disjuntas.
- **< 300 ms de latencia:** Farrell & Weir (2007) estabeleceram que atrasos acima de 300 ms sao inaceitaveis para controle de proteses. O alvo ideal e < 125 ms para que o usuario nao perceba o atraso.

> **Referencias:**
> - Mendes Jr., J. J. A., et al. (2023). How do sEMG segmentation parameters influence pattern recognition. *Biomedical Signal Processing and Control*, 81. DOI: referencia do artigo
> - Farrell, T. R., & Weir, R. F. (2007). The optimal controller delay for myoelectric prostheses. *IEEE Trans. on Neural Systems and Rehabilitation Engineering*, 15(1), 111-118. DOI: 10.1109/TNSRE.2007.891391
> - Parajuli, N., et al. (2019). Real-time EMG based pattern recognition control for hand prostheses. *Sensors*, 19(20), 4596. DOI: 10.3390/s19204596

---

## 3. Features (Caracteristicas Extraidas)

### 3.1 Conjunto TD4 (Padrao do Simulador)

O conjunto TD4 foi proposto por Phinyomark, Khushaba & Scheme (2018) especificamente para **sensores EMG vestiveis de baixa taxa de amostragem** (~200 Hz, como o Myo armband). Sao 4 caracteristicas por canal.

| # | Feature | Formula | Descricao |
|---|---------|---------|-----------|
| 1 | **MFL** (Maximum Fractal Length) | `log₁₀(√(Σᵢ(xᵢ₊₁ - xᵢ)²))` | Mede a complexidade fractal do sinal. Maior para sinais com mais variacao de alta frequencia. Robusto a variacao de amplitude. |
| 2 | **MSR** (Mean Square Root) | `(mean(√|x|))²` | Mede a amplitude media do sinal via raiz quadrada. Mais robusto a outliers que RMS. |
| 3 | **WAMP** (Willison Amplitude) | `Σᵢ f(|xᵢ₊₁ - xᵢ|)` onde `f(a) = 1 se a ≥ θ, 0 caso contrario` | Conta quantas diferencas consecutivas excedem um limiar θ = 0.05. Indica atividade muscular forte. |
| 4 | **LS** (L-Scale) | `(2/(N(N-1))) × Σᵢ₌₀ᴺ⁻¹ (2i - N + 1) × x_ordenado[i]` | Segundo L-momento. Mede a dispersao do sinal de forma robusta. Calculado via formula eficiente O(N log N) com dados ordenados. |

**Vetor de features:** 4 features × N canais = **16 features (4 canais)** ou **32 features (8 canais)**

**Por que TD4?** O artigo de referencia (Mendes Jr. et al., 2023) demonstrou que TD4 e o conjunto de features **menos sensivel a variacao de parametros de segmentacao** (comprimento de janela e sobreposicao), tornando-o mais robusto para sistemas embarcados em tempo real.

> **Referencia:** Phinyomark, A., Khushaba, R. N., & Scheme, E. (2018). Feature extraction and selection for myoelectric control based on wearable EMG sensors. *Sensors*, 18(5), 1615. DOI: 10.3390/s18051615

### 3.2 Conjunto TD9 (Superset do TD4)

O TD9 inclui 9 features por canal, sendo TD4 + 5 features adicionais. Definido em Phinyomark et al. (2018) e validado por Mendes Jr. et al. (2023) como o **conjunto com melhor desempenho geral** quando combinado com SVMR.

| # | Feature | Formula | Descricao |
|---|---------|---------|-----------|
| 1 | **LS** | `(2/(N(N-1))) × Σ(2i - N + 1) × x_ord[i]` | L-Scale — dispersao robusta (2o L-momento) |
| 2 | **MFL** | `log₁₀(√(Σ(xᵢ₊₁ - xᵢ)²))` | Complexidade fractal |
| 3 | **MSR** | `(mean(√|x|))²` | Amplitude robusta |
| 4 | **WAMP** | Contagem de `|diff(x)| ≥ θ` (θ=0.05) | Atividade acima do limiar |
| 5 | **ZC** | Contagem de cruzamentos por zero com limiar θ=0.02 | Informacao do dominio da frequencia |
| 6 | **RMS** | `√(mean(x²))` | Potencia do sinal |
| 7 | **IAV** | `Σ|xᵢ|` | Integral do valor absoluto — energia total |
| 8 | **DASDV** | `√((1/(N-1)) × Σ(xᵢ₊₁ - xᵢ)²)` | Desvio padrao absoluto das diferencas |
| 9 | **VAR** | `(1/(N-1)) × Σxᵢ²` | Variancia do sinal sEMG |

**Vetor de features:** 9 features × N canais = **36 features (4 canais)** ou **72 features (8 canais)**

**Nota:** TD9 = TD4 + {ZC, RMS, IAV, DASDV, VAR}. O conjunto classico de Hudgins (1993) — {MAV, WL, ZC, SSC} — e um conjunto separado, nao um subconjunto do TD9. O simulador tambem suporta o conjunto "Huang estendido" (14 features/canal) como opcao legada.

> **Referencias:**
> - Phinyomark, A., Khushaba, R. N., & Scheme, E. (2018). Feature extraction and selection for myoelectric control based on wearable EMG sensors. *Sensors*, 18(5), 1615. DOI: 10.3390/s18051615
> - Mendes Jr., J. J. A., et al. (2023). How do sEMG segmentation parameters influence pattern recognition. *Biomedical Signal Processing and Control*, 81.
> - Hudgins, B., Parker, P., & Scott, R. N. (1993). A new strategy for multifunction myoelectric control. *IEEE Trans. Biomedical Engineering*, 40(1), 82-94. DOI: 10.1109/10.204774

### 3.3 Limiares das Features

| Limiar | Valor | Usado em | Justificativa |
|--------|-------|----------|---------------|
| θ_ZC | 0.02 | Zero Crossings | Evita contagem de cruzamentos causados por ruido de baixa amplitude |
| θ_SSC | 0.02 | Slope Sign Changes | Idem — filtra flutuacoes insignificantes |
| θ_WAMP | 0.05 | Willison Amplitude | Conta apenas variacoes significativas (acima de 5% da escala) |

---

## 4. Classificadores

### 4.1 SVM-RBF (Support Vector Machine com kernel Radial Basis Function)

**Hiperparametros:**
| Parametro | Valor | Descricao |
|-----------|-------|-----------|
| C | 25.0 | Regularizacao — controla penalidade por erros de classificacao. Valores altos permitem margens menores mas menos erros de treinamento. |
| γ (gamma) | 0.5 | Largura do kernel RBF: `K(xⱼ, xₖ) = exp(-γ‖xⱼ - xₖ‖²)`. Valores altos tornam o modelo mais sensivel a pontos proximos. |
| kernel | RBF | Funcao de base radial — modela relacoes nao-lineares no espaco de features |
| probability | True | Habilita estimativa de probabilidade (Platt scaling) para confianca |

**Fonte dos hiperparametros:** Os valores C=25.0 e gamma=0.5 sao consistentes com os utilizados por Mendes Jr. et al. (2023) e Rodriguez-Tapia et al. (2019), que catalogaram tecnicas SVM para EMG. A otimizacao de C e gamma e critica quando o numero de classes cresce.

**Normalizacao:** StandardScaler (z-score) aplicado antes do SVM. Parametros estimados apenas no conjunto de treinamento para evitar vazamento de dados.

> **Referencias:**
> - Rodriguez-Tapia, B., et al. (2019). Support vector machine-based EMG signal classification techniques: A review. *Applied Sciences*, 9(20), 4402. DOI: 10.3390/app9204402
> - Cai, S., et al. (2019). SVM-based classification of sEMG signals. *Frontiers in Neurorobotics*, 13, 31. DOI: 10.3389/fnbot.2019.00031

### 4.2 LDA (Linear Discriminant Analysis)

**Hiperparametros:** Nenhum — conforme Mendes Jr. et al. (2023), o LDA "nao exigiu qualquer parametrizacao" no estudo.

**Justificativa:** LDA e o **classificador padrao-ouro (gold standard)** na literatura de controle mioeeletrico desde Englehart & Hudgins (2003). Rapido (<1 ms de inferencia), adequado para sistemas embarcados. Assume distribuicoes gaussianas e separabilidade linear.

> **Referencias:**
> - Mendes Jr. et al. (2023) — LDA sem parametrizacao
> - Englehart, K., & Hudgins, B. (2003). A robust, real-time control scheme for multifunction myoelectric control. *IEEE Trans. Biomedical Engineering*, 50(7), 848-854. DOI: 10.1109/TBME.2003.813539

### 4.3 Random Forest

**Hiperparametros:**
| Parametro | Valor | Descricao |
|-----------|-------|-----------|
| n_estimators | 30 | Numero de arvores de decisao — conforme Mendes Jr. et al. (2023): "30 branches" |
| random_state | 42 | Semente para reprodutibilidade |
| n_jobs | -1 | Paralelismo total durante treinamento |

**Justificativa:** Liu et al. (2019) demonstraram 91.67% de acuracia com Random Forest para reconhecimento de movimentos in-hand usando sEMG. RF e robusto a ruido e overfitting, e nao requer normalizacao dos dados.

> **Referencia:** Liu, Y., et al. (2019). SEMG-based human in-hand motion recognition using nonlinear time series analysis and random forest. *IEEE Access*, 7, 176991-177003. DOI: 10.1109/ACCESS.2019.2957668

### 4.4 Comparacao Esperada de Desempenho

| Classificador | Acuracia Esperada | Tempo de Inferencia | Referencia |
|---------------|-------------------|---------------------|-----------|
| LDA | 85-92% | < 1 ms | Englehart & Hudgins (2003) |
| SVM-RBF | 90-96% | 1-5 ms | Rodriguez-Tapia et al. (2019) |
| Random Forest | 88-95% | 5-20 ms | Liu et al. (2019) |

---

## 5. Geracao de Dados Sinteticos

### 5.1 Modelo de Sinal EMG Sintetico

O simulador gera sinais EMG sinteticos baseados em **perfis de ativacao muscular** por gesto. Cada canal produz:

```
sinal[ch] = ruido_gaussiano + somatorio_de_rajadas_de_unidades_motoras
```

**Componentes:**

1. **Ruido de base:** `N(0, σ)` onde `σ = ativacao[ch] × 0.3`
   - Modela o ruido de fundo proporcional ao nivel de ativacao

2. **Rajadas de unidades motoras (Motor Unit Action Potentials — MUAPs):**
   - Quantidade: `15 × ativacao[ch]` rajadas por janela (canais mais ativos = mais MUAPs)
   - Amplitude: `Uniforme(0.1, 0.5) × ativacao[ch]`
   - Frequencia: `Uniforme(20, 200)` Hz (faixa do sEMG)
   - Fase: `Uniforme(0, 2π)` (aleatoria)
   - Modelo: `amplitude × sin(2π × freq × t + fase)`

### 5.2 Perfis de Ativacao (4 canais)

Cada gesto tem um perfil de ativacao definido para 4 musculos do antebraco:

| Gesto | Ch0 (Flex. Dig. Sup.) | Ch1 (Flex. Carpi Rad.) | Ch2 (Ext. Dig. Com.) | Ch3 (Ext. Carpi Uln.) |
|-------|----------------------|------------------------|---------------------|----------------------|
| Repouso | 0.05 | 0.05 | 0.05 | 0.05 |
| Punho Fechado | 0.90 | 0.85 | 0.10 | 0.15 |
| Mao Aberta | 0.10 | 0.10 | 0.90 | 0.80 |
| Pinca | 0.70 | 0.60 | 0.30 | 0.20 |
| Apontar | 0.40 | 0.30 | 0.60 | 0.25 |
| Polegar Cima | 0.65 | 0.45 | 0.15 | 0.15 |
| Abducao Dedos | 0.15 | 0.10 | 0.70 | 0.60 |

**Origem dos valores:** Os perfis foram definidos com base na anatomia funcional dos musculos do antebraco:
- **Flexores** (Ch0, Ch1) dominam em gestos de preensao (punho fechado, pinca)
- **Extensores** (Ch2, Ch3) dominam em gestos de abertura (mao aberta, abducao)
- **Polegar cima** ativa os flexores (para fechar os outros dedos) mas nao os extensores (polegar usa musculatura intrinseca)

### 5.3 Variacao para Treinamento

Na geracao de dados de treinamento (train_dummy_model.py), adiciona-se variacao:
- **Amplitude:** `ativacao × Uniforme(0.7, 1.3)` — variacao de ±30% simula diferenca entre sujeitos
- **Rajadas:** 12 por unidade de ativacao (vs. 15 em tempo real)
- **200 amostras por gesto** (total: 1400 janelas para 7 gestos)

---

## 6. Mapeamento Gesto → Mao 3D

### 6.1 Sistema de Angulos Articulares

Cada dedo possui 3 articulacoes com angulos de **flexao** (curvatura):
- **MCP** (Metacarpofalangeana) — base do dedo
- **PIP** (Interfalangeana Proximal) — junta do meio
- **DIP** (Interfalangeana Distal) — ponta do dedo

Angulos positivos = flexao (dedo curvando para dentro).

Alem disso, o sistema suporta **abducao** (abertura lateral) na articulacao MCP para gestos como abducao dos dedos.

### 6.2 Angulos por Gesto

| Gesto | Polegar | Indicador | Medio | Anelar | Minimo |
|-------|---------|-----------|-------|--------|--------|
| **Repouso** | (15,10,5) | (20,15,10) | (20,15,10) | (25,15,10) | (25,15,10) |
| **Punho Fechado** | (60,50,40) | (90,90,80) | (90,90,80) | (90,90,80) | (90,90,80) |
| **Mao Aberta** | (0,0,0) | (0,0,0) | (0,0,0) | (0,0,0) | (0,0,0) |
| **Pinca** | (40,30,20) | (40,35,25) | (20,15,10) | (25,15,10) | (25,15,10) |
| **Apontar** | (50,40,30) | (0,0,0) | (90,90,80) | (90,90,80) | (90,90,80) |
| **Polegar Cima** | (0,0,0) | (90,90,80) | (90,90,80) | (90,90,80) | (90,90,80) |
| **Abducao** | (0,0,0) | (0,0,0) | (0,0,0) | (0,0,0) | (0,0,0) |

### 6.3 Abducao (Abertura Lateral)

| Gesto | Polegar | Indicador | Medio | Anelar | Minimo |
|-------|---------|-----------|-------|--------|--------|
| **Polegar Cima** | -40° | 0° | 0° | 0° | 0° |
| **Abducao Dedos** | -25° | -12° | 0° | +12° | +20° |
| **Demais gestos** | 0° | 0° | 0° | 0° | 0° |

### 6.4 Animacao

A transicao entre poses usa interpolacao **smoothstep**:
- Duracao: 200 ms
- Formula: `t_suave = t² × (3 - 2t)` — aceleracao e desaceleracao suaves
- Interpolacao linear entre angulos atual e alvo: `atual = (1-t) × atual + t × alvo`

---

## 7. Canais EMG (Musculos)

### 7.1 Configuracao de 4 Canais (Dataset Proprio)

Eletrodos bipolares Ag/AgCl posicionados conforme padrao **SENIAM** (Surface EMG for Non-Invasive Assessment of Muscles) sobre:

| Canal | Musculo | Funcao | Gestos Associados |
|-------|---------|--------|------------------|
| Ch0 | Flexor Superficialis Digitorum | Flexao dos dedos II-V | Punho fechado, pinca |
| Ch1 | Flexor Carpi Radialis | Flexao e desvio radial do punho | Punho fechado |
| Ch2 | Extensor Communis Digitorum | Extensao dos dedos II-V | Mao aberta, abducao |
| Ch3 | Extensor Carpi Ulnaris | Extensao e desvio ulnar do punho | Mao aberta |

**Justificativa da selecao:** Pares antagonistas (flexores e extensores) distribuidos circunferencialmente pelo antebraco capturam os padroes mioeletricos necessarios para discriminar os gestos-alvo. Esta distribuicao e consistente com abordagens reportadas na literatura.

### 7.2 Configuracao de 8 Canais (NinaPro DB5 — Myo Armband)

O Myo armband possui 8 eletrodos igualmente espacados ao redor do antebraco:

| Canal | Musculo Aproximado | Regiao |
|-------|-------------------|--------|
| Ch0 | Flexor Dig. Superficialis | Ventral |
| Ch1 | Flexor Carpi Radialis | Ventral |
| Ch2 | Brachioradialis | Lateral (radial) |
| Ch3 | Ext. Carpi Radialis | Lateral/Dorsal |
| Ch4 | Ext. Digitorum Communis | Dorsal |
| Ch5 | Ext. Carpi Ulnaris | Dorsal |
| Ch6 | Flexor Carpi Ulnaris | Medial (ulnar) |
| Ch7 | Palmaris Longus | Medial/Ventral |

---

## 8. Gestos e Mapeamento NinaPro

### 8.1 NinaPro DB5

O **NinaPro** (Non-Invasive Adaptive Prosthetics) e o banco de dados mais utilizado mundialmente para pesquisa em controle mioeeletrico. O **DB5** utiliza 2 Myo armbands (16 canais sEMG a 200 Hz) com 10 sujeitos realizando 52 movimentos.

**Exercicios utilizados no simulador:**
- **Exercicio 2:** 8 configuracoes isometricas da mao + 9 movimentos do punho (17 gestos)
- **Exercicio 3:** 23 movimentos funcionais de preensao

### 8.2 Mapeamento de Gestos

| Gesto do Simulador | NinaPro (Exercicio, Estimulo) | Descricao no NinaPro |
|---------------------|-------------------------------|----------------------|
| REST (0) | Qualquer exercicio, estimulo 0 | Repouso |
| FIST (1) | E2, estimulo 6 | Flexao dos dedos em punho |
| OPEN_HAND (2) | E2, estimulo 8 | Aducao dos dedos estendidos |
| PINCH (3) | E3, estimulo 14 | Pinca prismatica |
| POINT (4) | E2, estimulo 7 | Apontar com indicador |
| THUMBS_UP (5) | E2, estimulo 1 | Polegar para cima |
| FINGER_ABDUCTION (6) | E2, estimulo 5 | Abducao de todos os dedos |

> **Referencia:** Pizzolato, S., et al. (2017). Comparison of six electromyography acquisition setups on hand movement classification tasks. *PLOS ONE*, 12(10), e0186132. DOI: 10.1371/journal.pone.0186132

---

## 9. Diferencas: NinaPro DB5 vs Dataset Proprio

| Aspecto | NinaPro DB5 | Dataset Proprio (TCC) |
|---------|-------------|----------------------|
| **Canais** | 16 (2 Myo armbands) — usamos 8 | 4 (eletrodos bipolares) |
| **Taxa de amostragem** | 200 Hz | 1000 Hz |
| **Sensor** | Myo armband (consumo, seco) | Eletrodos Ag/AgCl com gel |
| **Hardware** | PC/Mac | ESP32 (embarcado) |
| **Amplificacao** | Interna no Myo | INA333 + TL082 customizado |
| **Gestos** | 52 movimentos (3 exercicios) | 7 gestos selecionados |
| **Sujeitos** | 10 saudaveis | 2 saudaveis |
| **Repeticoes** | 6 por gesto | 70 por gesto |
| **Duracao por repeticao** | 5s movimento + 3s repouso | 5s por repeticao |
| **Posicionamento** | Baseado no Myo (circunferencial) | SENIAM (musculos especificos) |
| **Resolucao ADC** | 8 bits (int8: -128 a 127) | 12 bits (ESP32 ADC) |
| **Impedancia de entrada** | N/A (integrado) | > 10 MΩ (INA333) |
| **CMRR** | N/A | > 80 dB (INA333) |
| **Filtro de notch** | Nao (digital posterior) | 60 Hz (hardware analogico) |

**Implicacoes para o simulador:**
- O NinaPro a 200 Hz e **upsampled para 1000 Hz** via `scipy.signal.resample` para compatibilidade com o pipeline do simulador
- O NinaPro usa `restimulus` (rotulo refinado) em vez de `stimulus` para labels mais limpos
- Os 8 canais do NinaPro (1 Myo) sao selecionados, nao os 16 (2 Myos)
- Features TD4 foram projetadas especificamente para a taxa do Myo (200 Hz), o que o torna ideal para esta comparacao

---

## 10. Modos de Uso do Simulador

### 10.1 Modo Sintetico (`--mode synthetic`)

Cicla automaticamente pelos 7 gestos (3-5s por gesto). O sinal EMG e gerado a partir dos perfis de ativacao. Util para demonstracao e validacao visual do pipeline.

```bash
python simulator/main.py --mode synthetic --features td4
```

### 10.2 Modo Teclado (`--mode keyboard`)

Teclas 0-6 selecionam o gesto diretamente. Sem `--generate-emg`, a pose da mao e definida diretamente (sem pipeline). Com `--generate-emg`, o sinal EMG sintetico e gerado e classificado pelo pipeline completo.

```bash
python simulator/main.py --mode keyboard --generate-emg --features td4
```

### 10.3 Modo Demonstracao (`--mode demo`)

Modo interativo para apresentacoes: **segure** uma tecla (0-6) para manter o gesto, **solte** para retornar ao repouso. Nao utiliza pipeline EMG nem classificador — a mao 3D responde diretamente as teclas.

```bash
python simulator/main.py --mode demo
```

### 10.4 Modo NinaPro (`--mode ninapro`)

Reproduz dados reais do NinaPro DB5 na **taxa nativa de 200 Hz** (sem upsampling). O sinal passa pelo pipeline completo (filtro 20-99 Hz → janelamento → features → classificador). O HUD exibe o **ground truth** do dataset com indicador verde [OK] ou vermelho [ERRO] comparando previsao vs real.

```bash
python simulator/main.py --mode ninapro \
    --data-path simulator/data/ninapro/1000116/s1/ \
    --model simulator/models/svm_model.joblib
```

### 10.5 Modo Headless (`--headless`)

Executa o pipeline sem interface grafica. Imprime resultados no terminal. Util para benchmarking de velocidade.

```bash
python simulator/main.py --mode synthetic --headless --features td4
```

### 10.6 Interacao 3D

Em todos os modos com visualizacao:
- **Rotacao da mao**: clique e arraste com o mouse para rotacionar em qualquer direcao
- **Dedos coloridos**: polegar (azul), indicador (verde), medio (branco), anelar (laranja), minimo (vermelho) — legenda no canto inferior esquerdo
- **ESC**: encerra o simulador

---

## 11. Resumo dos Parametros

| Categoria | Parametro | Valor | Referencia |
|-----------|-----------|-------|-----------|
| **Sinal** | Taxa de amostragem | 1000 Hz | Nyquist; Phinyomark 2018 |
| | Canais | 4 (proprio) / 8 (NinaPro) | Anatomia funcional |
| **Filtro** | Passa-banda | 20-400 Hz | Mendes Jr. 2023; Merletti & Farina 2020 |
| | Tipo | Butterworth IIR, ordem 4 | Phinyomark 2018 |
| **Janela** | Comprimento | 256 ms | Mendes Jr. 2023; Parajuli 2019 |
| | Sobreposicao | 75% (phi_o=0.25, passo: 64 ms) | Mendes Jr. 2023 |
| **Features** | Conjunto padrao | TD4: MFL, MSR, WAMP, LS | Phinyomark 2018 |
| | WAMP limiar | 0.05 | Phinyomark 2018 |
| | ZC/SSC limiar | 0.02 | Hudgins 1993 |
| **SVM** | C | 25.0 | Rodriguez-Tapia 2019 |
| | gamma | 0.5 | Rodriguez-Tapia 2019 |
| | kernel | RBF | Cai 2019 |
| **LDA** | parametrizacao | nenhuma (defaults) | Mendes Jr. 2023 |
| **RF** | n_estimators | 30 | Mendes Jr. 2023 |
| **Latencia** | Alvo maximo | < 300 ms | Farrell & Weir 2007 |
| | Alvo ideal | < 125 ms | Farrell & Weir 2007 |
