# webcam-new-gestures

## 🚀 Projeto
Grava, treina e reconhece novos gestos de mãos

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
  $ python collect-landmarks.py --label "hangloose"             # uses the webcam to collect hand landmarks data for that category
  $ s                           # save a single datapoint / frame
  $ r                           # record several datapoints / frames continuously
  $ q                           # close the webcam capture
  $ python train-model.py       # train a new model with the collected data
  $ python webcam-gesture-recognizer.py   # use the model to predict gestures from the webcam image
  $ q                           # close the webcam recognition
  $ deactivate                  # close the environment
```
