# I.ART - Assignment 2: Machine Learning

## Installing Dependencies

This project relies on a multitude of external libraries. It is highly suggested that a virtual environment is created to install the project dependencies.

It is assumed that a Linux environment is being used. If you are using some other environment, more information about virtual environments can be found [here](https://docs.python.org/3/library/venv.html).

To create a virtual environment, use it, and install project dependencies, please run the following commands:

```bash
mkdir .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Project

(Only possible after installing dependencies. Instructions above.)

Before running the web application, it is necessary that you train the provided models. It is normal if it takes a few minutes.

### Training Models

To train the models, please run the following command:

```bash
python run_training.py
```

### Running the Web Application

To launch the web application, please run the following command:

```bash
streamlit run run_webapp.py
```
