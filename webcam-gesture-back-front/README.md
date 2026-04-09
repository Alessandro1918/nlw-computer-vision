# webcam-gesture-back-front

## 🚀 Projeto
Refactor dos projetos "webcam-gesture-recognizer" e "webcam-new-gestures", separando em diferentes arquivos as tarefas de carregamento do modelo, processamento de imagem, e exibição dos resultados.

## 🗂️ Utilização

### 🔨 Setup:
Iniciar um [ambiente virtual em Python](https://docs.python.org/pt-br/3/library/venv.html):
```bash
  $ pip3 install virtualenv     # download virtualenv package
  $ python3.12 -m venv .venv    # create ".venv" folder at current dir
  $ . .venv/bin/activate        # start the environment
  $ pip install --upgrade pip   # update pip
```

### ▶️ Rodando o App:
```bash
  $ pip install --prefer-binary -r requirements.txt --verbose   # download dependencies
  $ python app.py   # start the script
  $ q               # close the webcam capture
  $ deactivate      # close the environment
```
