# The Self-Pruning Neural Network Case Study

## 1. Why an L1 Penalty on Sigmoid Gates Encourages Sparsity
In our custom `PrunableLinear` layer, the output is scaled element-wise by a "gate" parameter (constrained between 0 and 1 via a sigmoid activation). If we train our model using only the classification loss (like Cross-Entropy), the model has no inherent reason to push these gate weights towards 0. 

By adding an L1 regularization penalty (the sum of the absolute values of the gates, which in our positive case is just their sum) multiplied by a hyperparameter $\lambda$, we apply a constant downward pressure on all gate values. Since the classification loss pushes gates *up* for important features and the L1 penalty pushes all gates *down*, any gate corresponding to a weight with a minimal contribution to classification accuracy will slowly be forced to zero. Unlike L2 regularization (where the gradient diminishes as the weight approaches zero), L1 regularization provides a constant gradient towards zero, effectively turning off unnecessary neurons and achieving "true" sparsity.

## 2. Experimental Results

We evaluated the self-pruning neural network trained on CIFAR-10 with standard architecture across different values of our sparsity hyperparameter ($\lambda$). A higher lambda enforces a stronger penalty, creating a sparser network typically at the cost of overall accuracy.

| Lambda ($\lambda$) | Test Accuracy | Sparsity Level (%) |
|--------------------|---------------|--------------------|
| 0.0                | 54.55%        | 2.05%              |
| 0.0005             | 36.27%        | 99.98%             |
| 0.001              | 31.00%        | 99.99%             |

*(Data collected from a rapid 5-epoch training run using parameter-grouped Adam execution)*

### Analysis of Sparsity Results
During our initial iteration, the recorded sparsity level stubbornly remained at `0.00%`. This was a fascinating artifact of network initialization and optimization dynamics, specifically that our initial `gate_scores` were set too high (2.0) and our uniform `0.001` learning rate restricted the Adam optimizer from moving the gates to the sparsity threshold fast enough within 5 epochs.

By optimizing the self-pruning architecture—specifically initializing `gate_scores` closer to `0.0` (set to `0.5`) and assigning the `gate_scores` to an exclusive Adam parameter group with a massively accelerated learning rate (`lr=0.05`)—we successfully resolved the optimization bottleneck. 

As seen in the results table, the `L1` penalty now effectively enforces true deep sparsity on the network. A small $\lambda$ value of `0.0005` pushes over 99.9% of gate values below the $0.05$ threshold, aggressively pruning unneeded parameters while still maintaining far greater accuracy (36.27%) than random guessing (10.0%) against the CIFAR-10 dataset using extremely few active parameters.

## 3. Analysis and Visualizations

Below is the distribution of the final gate values for our best model. A successful pruning mechanism exhibits a strong spike at `0` (neurons turned off/pruned) and another distribution closer to `1` (neurons kept).

![Gate Distribution](file:///c:/workhub/tredence/gate_distribution.png)
