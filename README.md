# MLOps Technical Assessment

## Local Run

python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log

## Docker Run

docker build -t mlops-task .

docker run --rm mlops-task
