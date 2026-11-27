# Benchmark and Comparative Analytics for Quantum vs Classical Models
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)
import plotly.graph_objects as go
import plotly.express as px

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, latency_ms: float = 0.0) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {
        'Accuracy': float(accuracy_score(y_true, y_pred)),
        'Precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'Recall (Sensitivity)': float(recall_score(y_true, y_pred, zero_division=0)),
        'Specificity': float(specificity),
        'F1-Score': float(f1_score(y_true, y_pred, zero_division=0)),
        'ROC-AUC': float(roc_auc_score(y_true, y_proba)),
        'Latency (ms/sample)': float(latency_ms)
    }

def plot_roc_comparison(model_outputs: dict, y_test: np.ndarray) -> go.Figure:
    fig = go.Figure()
    
    colors = {
        'Quantum VQC': '#00d2ff',
        'Quantum QSVM': '#7928ca',
        'Support Vector Machine (RBF)': '#10b981',
        'Random Forest': '#f59e0b',
        'Logistic Regression': '#ec4899'
    }
    
    for name, data in model_outputs.items():
        proba = data['proba']
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        color = colors.get(name, '#ffffff')
        
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{name} (AUC = {auc:.3f})',
            line=dict(color=color, width=2.5)
        ))
        
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Baseline (AUC = 0.500)',
        line=dict(color='gray', dash='dash', width=1.5)
    ))
    
    fig.update_layout(
        title='ROC Curves: Quantum vs Classical Classifiers',
        xaxis_title='False Positive Rate (1 - Specificity)',
        yaxis_title='True Positive Rate (Sensitivity)',
        template='plotly_dark',
        height=480,
        legend=dict(x=0.55, y=0.1, bgcolor='rgba(0,0,0,0.5)', bordercolor='rgba(255,255,255,0.2)', borderwidth=1),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_radar_metrics(metrics_df: pd.DataFrame) -> go.Figure:
    categories = ['Accuracy', 'Precision', 'Recall (Sensitivity)', 'Specificity', 'F1-Score', 'ROC-AUC']
    fig = go.Figure()

    colors = {
        'Quantum VQC': 'rgba(0, 210, 255, 0.3)',
        'Quantum QSVM': 'rgba(121, 40, 202, 0.3)',
        'Support Vector Machine (RBF)': 'rgba(16, 185, 129, 0.25)',
        'Random Forest': 'rgba(245, 158, 11, 0.25)',
        'Logistic Regression': 'rgba(236, 72, 153, 0.25)'
    }
    line_colors = {
        'Quantum VQC': '#00d2ff',
        'Quantum QSVM': '#a855f7',
        'Support Vector Machine (RBF)': '#10b981',
        'Random Forest': '#f59e0b',
        'Logistic Regression': '#ec4899'
    }

    for model_name in metrics_df.index:
        values = [metrics_df.loc[model_name, cat] for cat in categories]
        values.append(values[0])  # close loop
        cats_closed = categories + [categories[0]]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=cats_closed,
            fill='toself',
            fillcolor=colors.get(model_name, 'rgba(255,255,255,0.1)'),
            line=dict(color=line_colors.get(model_name, '#ffffff'), width=2),
            name=model_name
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0.5, 1.0], gridcolor='#334155'),
            angularaxis=dict(gridcolor='#334155', linecolor='#64748b')
        ),
        template='plotly_dark',
        height=500,
        title='Performance Metric Profile (Quantum vs Classical)',
        legend=dict(orientation='h', y=-0.15, x=0.0)
    )
    return fig

def plot_confusion_matrix_grid(model_outputs: dict, y_test: np.ndarray) -> go.Figure:
    from plotly.subplots import make_subplots
    model_names = list(model_outputs.keys())
    n = len(model_names)
    
    fig = make_subplots(
        rows=1, cols=n,
        subplot_titles=[name.replace('Support Vector Machine (RBF)', 'SVM (RBF)') for name in model_names],
        horizontal_spacing=0.04
    )
    
    for i, name in enumerate(model_names, 1):
        pred = model_outputs[name]['pred']
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        # labels: TN=[0,0], FP=[0,1], FN=[1,0], TP=[1,1]
        
        fig.add_trace(
            go.Heatmap(
                z=cm,
                x=['Pred Benign', 'Pred Pathogenic'],
                y=['True Benign', 'True Pathogenic'],
                colorscale='Viridis',
                showscale=(i == n),
                text=cm,
                texttemplate='%{text}',
                textfont=dict(size=14, color='white')
            ),
            row=1, col=i
        )
        
    fig.update_layout(
        title='Confusion Matrices Across All Evaluated Models',
        template='plotly_dark',
        height=320,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_quantum_feature_space(X_quantum: np.ndarray, y: np.ndarray, sample_point: np.ndarray = None) -> go.Figure:
    fig = go.Figure()
    
    benign_mask = (y == 0)
    patho_mask = (y == 1)
    
    fig.add_trace(go.Scatter(
        x=X_quantum[benign_mask, 0],
        y=X_quantum[benign_mask, 1],
        mode='markers',
        name='Benign Variants',
        marker=dict(color='#10b981', size=7, opacity=0.7, symbol='circle')
    ))
    
    fig.add_trace(go.Scatter(
        x=X_quantum[patho_mask, 0],
        y=X_quantum[patho_mask, 1],
        mode='markers',
        name='Pathogenic Variants',
        marker=dict(color='#ef4444', size=7, opacity=0.7, symbol='diamond')
    ))
    
    if sample_point is not None:
        fig.add_trace(go.Scatter(
            x=[sample_point[0]],
            y=[sample_point[1]],
            mode='markers',
            name='Current Query Variant',
            marker=dict(color='#00d2ff', size=16, symbol='star', line=dict(color='white', width=2))
        ))
        
    fig.update_layout(
        title='Quantum Feature Register (Q0 vs Q1 Angle Embeddings)',
        xaxis_title='Qubit 0 Phase Angle phi_0 (radians)',
        yaxis_title='Qubit 1 Phase Angle phi_1 (radians)',
        template='plotly_dark',
        height=450,
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(0,0,0,0.5)')
    )
    return fig
