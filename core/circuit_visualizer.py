# Quantum Circuit & Statevector Visualization
import numpy as np
import pennylane as qml
import plotly.graph_objects as go

def generate_circuit_ascii(engine, x_sample: np.ndarray) -> str:
    """Generate human-readable ASCII circuit diagram via PennyLane."""
    x_clean = np.asarray(x_sample, dtype=float).flatten()[:engine.n_qubits]
    weights = engine.vqc_weights if engine.vqc_weights is not None else np.zeros((engine.n_layers, engine.n_qubits, 2))
    bias = engine.vqc_bias
    
    drawer = qml.draw(engine._vqc_qnode, show_all_wires=True)
    try:
        circuit_str = drawer(weights, bias, x_clean)
    except Exception as e:
        circuit_str = f"Circuit representation: {engine.n_qubits} qubits, {engine.n_layers} layers.\n" + str(e)
    return circuit_str

def plot_computational_basis_distribution(statevector: np.ndarray, n_qubits: int = 4) -> go.Figure:
    """Plot probability distribution |c_k|^2 over all 2^n computational basis states."""
    probs = np.abs(statevector) ** 2
    n_states = len(probs)
    basis_labels = [f"|{bin(i)[2:].zfill(n_qubits)}>" for i in range(n_states)]
    
    # Highlight top 3 most probable states
    top_indices = np.argsort(probs)[-3:]
    colors = ['#00d2ff' if i in top_indices else '#3b82f6' for i in range(n_states)]
    
    fig = go.Figure(go.Bar(
        x=basis_labels,
        y=probs,
        marker=dict(color=colors, line=dict(color='#ffffff', width=1)),
        text=[f"{p:.3f}" if p > 0.03 else "" for p in probs],
        textposition='outside'
    ))
    
    fig.update_layout(
        title=f"Hilbert Space Statevector Superposition (|psi> = sum c_k |k> on {n_qubits} Qubits)",
        xaxis_title="Computational Basis State |k>",
        yaxis_title="Probability |c_k|^2",
        template='plotly_dark',
        height=380,
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(tickangle=-45)
    )
    return fig

def plot_bloch_sphere_vectors(statevector: np.ndarray, n_qubits: int = 4) -> go.Figure:
    """Compute single-qubit Bloch vectors (rx, ry, rz) from reduced density matrices."""
    bloch_vectors = []
    
    # Pauli matrices
    sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
    
    psi = statevector.reshape([2] * n_qubits)
    
    for q in range(n_qubits):
        # Trace out all qubits except q
        axes = [i for i in range(n_qubits) if i != q]
        # Density matrix rho = |psi><psi|
        rho_q = np.tensordot(psi, psi.conj(), axes=(axes, axes))
        
        rx = float(np.real(np.trace(rho_q @ sigma_x)))
        ry = float(np.real(np.trace(rho_q @ sigma_y)))
        rz = float(np.real(np.trace(rho_q @ sigma_z)))
        bloch_vectors.append((rx, ry, rz))

    fig = go.Figure()
    
    # Wire colors
    qubit_colors = ['#00d2ff', '#7928ca', '#10b981', '#f59e0b', '#ec4899', '#6366f1']
    
    categories = ['<X> (Superposition)', '<Y> (Phase)', '<Z> (Basis Alignment)']
    for q, (rx, ry, rz) in enumerate(bloch_vectors):
        color = qubit_colors[q % len(qubit_colors)]
        fig.add_trace(go.Bar(
            name=f"Qubit q{q}",
            x=categories,
            y=[rx, ry, rz],
            marker_color=color
        ))
        
    fig.update_layout(
        barmode='group',
        title='Individual Qubit Bloch Expectation Values <X>, <Y>, <Z>',
        yaxis=dict(range=[-1.05, 1.05], title='Expectation Value', gridcolor='#334155'),
        template='plotly_dark',
        height=360,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation='h', y=1.12, x=0.0)
    )
    return fig
