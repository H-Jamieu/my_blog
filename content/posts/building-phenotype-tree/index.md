---
title: Building a Phenotype Tree Using Classification Models
date: 2026-08-26T14:11:10.000Z
draft: false
tags: ["Machine Learning", "Statistics"]
---
## The Phenotype Tree
Phenotype trees can be built from image classification models! In this blog post, I'll show you how I built one from an image classification model. Then I'll try to analyse the theory behind it.

{{< figure src="species_dendogram.png" align="center" alt="**Fig 1. Species Phenotype Tree** built from the model weights." link="species_dendogram.png" >}}

**Fig 1. Ostracod Species Phenotype Tree** built from the model weights.

The dataset I used here is the [Noisy Ostracods Dataset](https://huggingface.co/datasets/Jiamian/noisy-ostracods). The dataset contained 139 entries for ostracod species from Hong Kong. However, the entries can't be interpreted as *species* in the biological sense because the dataset contains substantial label noise, including misspellings of certain species names. Full details are discussed in [my article](https://arxiv.org/abs/2412.02313).

Here, the main goal is to discuss how to use models trained on this dataset to build such a tree. First, let's look at the tree. We can see that it successfully grouped species from the same genus together. For example, six species in the genus *Loxoconcha* are grouped in the same area. They are *Loxoconcha kattoi*, *Loxoconcha cf. kattoi*, *Loxoconcha zhejiangensis*, *Loxoconcha malayensis*, *Loxoconcha epeterseni* and *Loxoconcha japonica*. They appear next to each other in the <span style="color:green">green</span> group in the dendrogram. However, the tree failed to group *Loxoconcha aff. viva* and *Loxoconcha hattorii* with those six species. These two are shown in <span style="color:orange">orange</span>.

To get a sense of how much data backs each of these *Loxoconcha* species, the table below shows the number of training images per species, along with whether the tree grouped it with the other five species.

<div style="display:flex; justify-content:center;">


|             Species             | Training Images |                  Group                  |
| :------------------------------: | :-------------: | :--------------------------------------: |
|     *Loxoconcha malayensis*     |       942       |  <span style="color:green">green</span>  |
|    *Loxoconcha zhejiangensis*    |       185       |  <span style="color:green">green</span>  |
|      *Loxoconcha japonica*      |       177       |  <span style="color:green">green</span>  |
|     *Loxoconcha epeterseni*     |       119       |  <span style="color:green">green</span>  |
|       *Loxoconcha kattoi*       |       116       |  <span style="color:green">green</span>  |
|     *Loxoconcha cf. kattoi*     |       66       |  <span style="color:green">green</span>  |
|       *Loxoconcha pulchra*       |       13       | <span style="color:orange">orange</span> |
|      *Loxoconcha hattorii*      |        9        | <span style="color:orange">orange</span> |
|      *Loxoconcha aff. viva*      |        7        | <span style="color:orange">orange</span> |
| *Loxoconcha cf. uranouchiensis* |        6        | <span style="color:orange">orange</span> |
|     *Loxoconcha cf. kosugi*     |        5        | <span style="color:orange">orange</span> |
|    *Loxoconcha aff. hattorii*    |        2        | <span style="color:orange">orange</span> |
| *Loxoconcha aff. uranouchiensis* |        2        | <span style="color:orange">orange</span> |
|      *Loxoconcha cf. viva*      |        1        | <span style="color:orange">orange</span> |
|      *Loxoconcha ocellata*      |        1        | <span style="color:orange">orange</span> |

</div>

**Table 1. *Loxoconcha* species and their groups, ranked by training image count.**

As shown in **Table 1**, the grouping aligns closely with the training image count. This is what I expected, as the quality of the model's representation of a class correlates positively with the number of images in that class. As a result, I believe such a tree should be treated as a research preview only. I would avoid drawing biological or phenotypic conclusions from it unless all the following conditions are met.

1. Each class has a sufficient number of images. Based on my experience, I recommend more than 200 per class.
2. Each image is of sufficient quality for a human taxonomist to identify the species from the image alone.
3. The labels are free of errors.
4. The models are sufficiently trained, which I define here as achieving over 95% accuracy on a separate test set.

Once all these conditions are met, we can carry out a formal analysis based on the tree.

## How to build the tree

First, let's take a closer look at the classification model. A classification model can be understood as a compression machine. It compresses the image into a fixed-length vector, usually with many dimensions, like 1024 in [`ResNet-50`](https://docs.pytorch.org/vision/main/_modules/torchvision/models/resnet.html#resnet50). In computing, an RGB image is represented as a `width x height x 3` tensor. If the input image has a resolution of `1000 x 1000`, we need 3 million numbers to represent it. So a neural network is a highly efficient compression machine.

{{< figure src="classification_model.png" align="center" alt="**Fig 2. A closer look at classification models**" link="classification_model.png" >}}

**Fig 2. A closer look at classification models.** Ostracod images are compressed into vectors regardless of model architecture.

**Figure 2** shows the compression mechanism using an ostracod as an example. Here, I used the term “encoder” to simplify the description of the neural network layers up to the penultimate layer. This simplification applies to convolutional neural networks (CNNs), vision transformers (ViTs) and combinations of the two. The input ostracod image is compressed multiple times in the encoder layers (though this is slightly inaccurate for ViTs). The compressed input is then passed to the penultimate embedding layer. In the figure, I used the term **flattened encoder output** for the embedding layer's output. In a typical CNN, a pooling operation maps the penultimate layer's output channels to the embedding dimension, usually through average pooling or max pooling. For vision transformers, we either use the `cls` token directly or apply average pooling to all visual tokens. After these operations, we have a 1-D vector representing the image. Now we can take a closer look at what exactly happens in the last layer in **Figure 3**.

{{< figure src="last_layer.png" align="center" alt="**Fig 3. The last layer of a classification model in a nutshell**" link="last_layer.png" >}}

**Fig 3. The last layer of a classification model in a nutshell.** The last layer maps the embeddings to the output space.

**Figure 3** shows how the model makes a prediction from the embeddings. Classification is surprisingly easy. We just use the 1-D embedding vector of each ostracod image, denoted by ***Z***. In **Figure 3**, we assume the embedding has *m* dimensions and the classifier has *n* output dimensions. The last layer can be understood as a matrix multiplication that maps an *m*-dimensional vector to an *n*-dimensional class space. In the example of the *Noisy Ostracods* dataset, if the model is ResNet-50, *m* equals 2048 and *n* is 139 at the species level. The final layer aims to project the high-dimensional embedding space into the target class space.

If we take a closer look at the layer weights, we can see a simple *m* × *n* matrix. Each neuron in the final classification layer uses an *m* × 1 weight vector to produce a logit from the penultimate layer's embeddings. We can view the *m* × *n* weight matrix as *n* such vectors stacked side by side, one for each class. **We found that each class has its own representation in the weights of the model!** Each logit is then compared with the other logits in the same layer to make the final prediction. In the example shown in **Figure 3**, the predicted species is *Morkhovenia inconspicua*.

The class vector, shown as *w(n,n)* in **Figure 3**, is the target of my analysis. Since there is a one-to-one relationship between vectors and classes, I hypothesise that each vector could be a numerical proxy for the corresponding class. Under this hypothesis, each weight vector represents its class. We can apply various statistical methods to it. I used the following steps to build the dendrogram or, from a biological perspective, a phenotype tree.

1. Calculate the distance between each pair of class vectors (here I used Euclidean distance).
2. Apply Ward's method to build the tree.

The steps are surprisingly simple once we connect these facts. Each class is a species, and each species has a vector. We can calculate the distance matrix and then use it to build a dendrogram. Since the model was trained on images of ostracods and each class corresponds to one species, we can view the dendrogram from a biological perspective as the phenotype tree we're familiar with! Instead of the discrete data usually used to build such a tree, this one is based on the high-dimensional vectors the model learnt during training.

## One possible explanation

Classes with few images have fewer chances to receive gradient updates during training. Their weights therefore stay closer to their initial values, which are close to zero under Kaiming initialisation.

## Model and code

- [EfficientNetV2-L model weights (.pth, 450 MB)](https://drive.google.com/file/d/1CGmKUvjhy71jRUBSzXU1j5YDBi0Yj1Do/view?usp=drive_link)
- [Phenotype tree visualisation code (Jupyter notebook)](https://drive.google.com/file/d/1qxc7Ln5Zfm5o9D9DlCAWfDVQmX_idLKP/view?usp=drive_link)
