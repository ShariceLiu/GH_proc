"""Random 400-wine subset, 360/40 split, four independently fitted MAP models."""
from tabular_plugin_experiment import prepare, run_model, summarize, ROOT, MODELS
from validate_tabular_plugin_experiment import validate
from threadpoolctl import threadpool_limits

OUTPUT=ROOT/'figure/wine_400_train360_plugin'

def main():
    folder,data,config=prepare('wine',n_train=360,sample_size=400,sample_seed=27026,
                               split_seed=17026,output=OUTPUT,starts=24)
    for model in MODELS:
        run_model(folder,data,config,model)
    summarize(('wine',),output=OUTPUT,destination=OUTPUT)
    validate(('wine',),output=OUTPUT,destination=OUTPUT)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
