# EMG Gesture Simulator

Simulador de classificacao de gestos EMG com mao protetica 3D.

```bash
pip install -r requirements.txt
python main.py --mode demo          # demonstracao interativa
python main.py --mode synthetic     # auto-cicla gestos
python main.py --mode ninapro --data-path data/ninapro/1000116/s1/ --model models/svm_model.joblib
```

## Documentacao

| Documento | Conteudo |
|-----------|----------|
| [Guia de Uso](documentation/GUIA_USO_TERMINAL.md) | Comandos, flags, outputs esperados |
| [Documentacao Tecnica](documentation/DOCUMENTACAO_TECNICA.md) | Parametros, features, filtros, referencias |
| [Documentacao do Simulador](documentation/README_SIMULADOR.md) | Arquitetura, modos, estrutura de arquivos |
| [Coleta/Firmware](documentation/README_FIRMWARE.md) | Protocolos de coleta ESP32, formato CSV |
