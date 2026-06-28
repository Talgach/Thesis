import wandb
api = wandb.Api()
run = api.run("/ahmed-riasat-/backdoor_nlp_sentiment140_LSTM_update/runs/3gsopfuy")

print(run.summary)
print(run.history())