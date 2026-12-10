# FIRA
Pytorch implementations for "Zoom-in: Multimodal Recommendation with Fine-grained Item Representation and Alignment"  

## Data  
The interaction data is shared at `data/`. The modal features can be downloaded from Google Drive: [Baby/Sports/Microlens](https://drive.google.com/drive/folders/1_7T9WFIHAAPbcED1VJEBEGRHkP2JV9OR?usp=sharing).
The data already contains text and image features extracted from Sentence-Transformers and CNN, as well as CLIP VIT_B/32 and CLIP VIT_B/16.

## Model
The model implementation code is shared at `src/models/`. 

## Training logs and paramters
The logs and parameters are shared at `src/log/` and `src/configs/`, respectively.


## Hyper-parameter values as explored for baselines. 
Values within `[...]` are explored in different settings.

| Models | Hyper-parameters |
|---|---|
| BPR | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01] |
| LightGCN | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4] |
| DGCF | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], intents: [1, 2, 4, 8] |
| VBPR | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01] |
| MMGCN | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4] |
| DMRL | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], factors: [1, 2, 4, 8] |
| GRCN | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4] |
| LATTICE | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], MM_GCN_layers: [1, 2, 3, 4], knn_k: [2, 4, 6, 8, 10, 20], dropout: [0.1, 0.2, 0.3, 0.4, 0.5] |
| SLMRec | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], ssl_alpha: [0.01, 0.05, 0.1, 0.5, 1.0], ssl_temp: [0.1, 0.2, 0.5, 1.0], dropout: [0.1, 0.2, 0.3, 0.4, 0.5] |
| BM3 | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], dropout: [0.1, 0.2, 0.3, 0.4, 0.5] |
| MGCN | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], MM_GCN_layers: [1, 2, 3, 4], cl_weight: [0.001, 0.01, 0.1], knn_k: [2, 4, 6, 8, 10, 20] |
| FREEDOM | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], MM_GCN_layers: [1, 2, 3, 4], knn_k: [2, 4, 6, 8, 10, 20], agg_weight: [0.1, 0.2, 0.3, ..., 1.0], dropout: [0.1, 0.2, 0.3, 0.4, 0.5] |
| LGMRec | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], hyper_layers: [1, 2, 3, 4], hyper_edge: [2, 4, 8, 16], cl_weight: [0.001, 0.01, 0.1], dropout: [0.1, 0.2, 0.3, 0.4, 0.5], agg_weight: [0.1, 0.2, ..., 1.0] |
| GUME | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], hyper_layers: [1, 2, 3, 4], loss_weight: [0.0001, 0.001, 0.01, 0.1] |
| MIG-GT | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], MM_GCN_layers: [1, 2, 3, 4], knn_k: [2, 4, 6, 8, 10, 20], agg_weight: [0.1, 0.2, 0.3, ..., 1.0], dropout: [0.1, 0.2, 0.3, 0.4, 0.5] |
| TMLP | learning_rate: [0.0001, 0.001, 0.01, 0.1], regularization: [0.001, 0.01], GCN_layers: [1, 2, 3, 4], FC_layers: [1, 2, 3, 4], knn_k: [2, 4, 6, 8, 10, 20], cl_weight: [0.01, 0.1, 1.0, 1.5, 2.0], agg_weight: [0.1, 0.2, 0.3, ..., 1.0], dropout: [0.1, 0.2, 0.3, 0.4, 0.5] |
