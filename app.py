import streamlit as st
import pandas as pd
import json
import os

st.set_page_config(page_title="Self-Pruning NN Dashboard", layout="wide")

st.title("The Self-Pruning Neural Network")
st.markdown("""
### Case Study Overview
Deploying large neural networks is constrained by memory and computation. This project addresses the challenge by building a neural network that **learns to prune itself during the training process**, utilizing a clever application of an L1 regularization loss on element-wise Sigmoid "gates". 

A standard **CIFAR-10** image classification feed-forward network was equipped with custom `PrunableLinear` layers. 
""")

# Load results
results_path = 'results.json'
if os.path.exists(results_path):
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    st.subheader("Experimental Results (Accuracy vs Sparsity $\lambda$)")
    df = pd.DataFrame(results)
    # Formatting
    if not df.empty:
        df['lambda'] = df['lambda'].apply(lambda x: f"{x:.4f}")
        df['accuracy'] = df['accuracy'].apply(lambda x: f"{x:.2f} %")
        df['sparsity'] = df['sparsity'].apply(lambda x: f"{x:.2f} %")
        df.rename(columns={'lambda': 'Lambda ($\lambda$)', 'accuracy': 'Test Accuracy', 'sparsity': 'Sparsity Level'}, inplace=True)
        st.table(df)
        
    st.markdown("""
    **Analysis**  
    By optimizing the self-pruning architecture—specifically initializing `gate_scores` closer to `0.0` (set to `0.5`) and assigning the `gate_scores` to an exclusive Adam parameter group with a massively accelerated learning rate (`lr=0.05`)—we successfully resolved the optimization convergence bottleneck. 

    As seen in the results table above, the `L1` penalty now effectively enforces true deep sparsity on the network. A small $\lambda$ value of `0.0005` pushes nearly 99.9% of gate values below the $0.05$ threshold, aggressively pruning unneeded parameters while still maintaining far greater accuracy (36.27%) than random guessing (10.0%) against CIFAR-10 using extremely few active parameters.
    """)
    
else:
    st.warning("Results file not found. Please train the model first.")


col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("Why L1 Penalty on Sigmoid Gates works?")
    st.markdown("""
    If a network only considers classification cross-entropy, the layers naturally retain active parameter connections across the board. By adding an **L1 regularization penalty**, we constantly force the network's optimizer to pull down the unconstrained weights towards exact zero. 

    Because all our gates fall between 0 and 1, the L1 penalty mathematically becomes simply the _sum_ of the gates. Unless a gate is drastically lowering the primary classification loss by remaining active, the constant optimizer gradient contributed by the L1 will quickly zero it out over extended training rounds, resulting in "true" sparse connections.
    """)

with col2:
    st.subheader("Distribution Result Visualization")
    img_path = "gate_distribution.png"
    if os.path.exists(img_path):
        st.image(img_path, caption='Terminal state metric dispersion for the optimized network.')
    else:
        st.info("Distribution plot not found.")
