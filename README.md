# SenID

Can a model trained on mouse cells recognise senescence in human cells? During my MSc in Data Science at Brown, I built image classifiers to test whether the shape and appearance of a cell nucleus carry signals that transfer between species.

[Read the illustrated report](https://nikolaitennant.com/reports/senid/) · [Original team report (PDF)](Report/SenID%20-%20Write%20up.pdf) · [Presentation (PDF)](Report/SenID.pdf)

## What transferred

We compared a custom convolutional network with ResNet50. With human nuclei as the test set, ResNet50 achieved a ROC AUC of **0.947** after training on human cells and **0.848** after training on mouse cells. The mouse-trained model could still distinguish cycling from senescent human cells, although performance fell across species. LIME visualisations often highlighted the nuclear rim. The smaller number of senescent examples limits what the comparison can establish.

## Explore the analysis

- [Images](Data/) are organised by cell state and species.
- [Code](Code/) covers preprocessing, model training, evaluation and visualisation. The training and test species are configured in [the main script](Code/main.py).
- [Evaluation figures](Visualizations/) include ROC curves, confusion matrices and example LIME explanations across the training and test combinations.

The original environments are recorded for [Apple Silicon](requirements/SenID-Mac%28M1%29-GPU.yml) and [Windows with a GPU](requirements/SenID-Windows-GPU.yml). For the Apple Silicon configuration, run the following from the repository root. Use the Windows environment file for that platform.

~~~sh
conda env create -f "requirements/SenID-Mac(M1)-GPU.yml"
conda activate SenID
cd Code
python main.py
~~~

The sampler sorts image filenames before applying the seed in `Code/main.py`. Copies of the same data therefore select the same nuclei even if the filesystem lists them in a different order. The original report predates this change and its exact image assignments were not recorded here.

## Contributors and citation

Anthony Agudelo cultured and imaged the cells. Nikolai Tennant developed and evaluated the image classifiers. Anthony Agudelo, Matt Murakami and Nikolai Tennant co-authored the 2023 Brown project report. The original report is unpublished. [Citation metadata](CITATION.cff)
