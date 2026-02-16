import torch
from transformers import BertTokenizer, BertForMaskedLM
# !pip install python-Levenshtein
from Levenshtein import distance


model = BertForMaskedLM.from_pretrained('bert-base-uncased', return_dict=True)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
log_softmax = torch.nn.LogSoftmax(dim=0)
mask_token = tokenizer.mask_token



# Takes a sentence and outputs the log probability
# of that sentence according to BERT
def log_prob(sentence: str):
  token_ids = tokenizer.encode(sentence, return_tensors='pt') # tokenize, get list of token IDs
  mask_id = tokenizer.convert_tokens_to_ids(mask_token) # get mask ID

  sum_log_probs = 0
  # Get log prob of each token in sentence
  for i in range(len(token_ids)):
    # Make a copy of the tokenized sentence with just that word masked
    masked_token_ids = token_ids.clone().detach()
    masked_token_ids[0][i] = mask_id

    # Get log prob of the masked word
    output = model(masked_token_ids)
    log_probs = log_softmax(output[0].squeeze(0)[i])
    target_id = token_ids[0][i] # get the logsoftmax of the index corresponding to the masked word
    log_prob_of_this_token = log_probs[target_id]

    sum_log_probs += log_prob_of_this_token.item()

  return sum_log_probs


log_prob('This is a medium-siezd setnence wih a few typos')
# [<MASK> is a medium-siezd]