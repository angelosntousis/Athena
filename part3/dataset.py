from datasets import load_dataset

ds = load_dataset('stanfordnlp/imdb', cache_dir='/scratch-shared/Athena/hf_cache')

print(ds['train'][0])