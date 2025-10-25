import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, transpile
from qiskit_aer import Aer
from qiskit_aer.noise import NoiseModel, depolarizing_error

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


def get_all_possible_states(max_qubits):
    """Generate all possible states for up to max_qubits."""
    all_states = {}
    for nq in range(2, max_qubits + 1):
        states = {f"{i:0{nq}b}": 0.0 for i in range(2**nq)}
        all_states.update(states)
    return all_states


def create_random_circuit(num_qubits):
    circuit = QuantumCircuit(num_qubits, num_qubits)  # Add classical bits for measurement
    depth = random.randint(5, 15)
    gate_counts = {'H': 0, 'CNOT': 0, 'RX': 0, 'RY': 0}
    
    for _ in range(depth):
        # Get available qubits
        available_qubits = [q for q in range(num_qubits)]
        used_qubits = set()
        
        # Try to apply gates until we can't anymore
        while available_qubits:
            gate_type = random.choice(['H', 'CNOT', 'RX', 'RY'])
            
            if gate_type == 'H':
                if not available_qubits:
                    break
                q = random.choice(available_qubits)
                circuit.h(q)
                gate_counts['H'] += 1
                available_qubits.remove(q)
                
            elif gate_type == 'CNOT':
                if len(available_qubits) < 2:
                    break
                c = random.choice(available_qubits)
                available_qubits.remove(c)
                t = random.choice(available_qubits)
                available_qubits.remove(t)
                circuit.cx(c, t)
                gate_counts['CNOT'] += 1
                
            else:  # RX or RY
                if not available_qubits:
                    break
                q = random.choice(available_qubits)
                angle = random.uniform(0, 2 * np.pi)
                if gate_type == 'RX':
                    circuit.rx(angle, q)
                    gate_counts['RX'] += 1
                else:
                    circuit.ry(angle, q)
                    gate_counts['RY'] += 1
                available_qubits.remove(q)
    
    # Add measurements at the end
    circuit.measure_all()
    
    return circuit, gate_counts


def get_circuit_features(circuit, gate_counts):
    num_qubits = circuit.num_qubits
    depth = circuit.depth()
    total_gates = sum(gate_counts.values())
    return {
        'num_qubits': num_qubits,
        'depth': depth,
        'H_count': gate_counts['H'],
        'CNOT_count': gate_counts['CNOT'],
        'RX_count': gate_counts['RX'],
        'RY_count': gate_counts['RY'],
        'gate_density': total_gates / (num_qubits * depth) if num_qubits * depth > 0 else 0
    }


def simulate_circuit(circuit, noise_model=None):
    backend = Aer.get_backend('aer_simulator')
    qc = transpile(circuit, backend)
    shots = 1000
    
    try:
        if noise_model:
            job = backend.run(qc, shots=shots, noise_model=noise_model)
        else:
            job = backend.run(qc, shots=shots)
        
        result = job.result()
        counts = result.get_counts()
        
        if not counts:
            num_qubits = circuit.num_qubits
            return {f"{i:0{num_qubits}b}": 1.0/(2**num_qubits) 
                   for i in range(2**num_qubits)}
        
        # Convert counts to proper binary format
        formatted_counts = {}
        for state, count in counts.items():
            # Remove any spaces and ensure proper binary format
            clean_state = state.replace(" ", "")
            formatted_counts[clean_state] = count
        
        total = sum(formatted_counts.values())
        return {k: v / total for k, v in formatted_counts.items()}
    except Exception as e:
        print(f"Simulation error: {str(e)}")
        num_qubits = circuit.num_qubits
        return {f"{i:0{num_qubits}b}": 1.0/(2**num_qubits) 
               for i in range(2**num_qubits)}


def create_noise_model():
    nm = NoiseModel()
    e1 = depolarizing_error(0.1, 1)
    nm.add_all_qubit_quantum_error(e1, ['h', 'rx', 'ry'])
    e2 = depolarizing_error(0.1, 2)
    nm.add_all_qubit_quantum_error(e2, ['cx'])
    return nm


def calculate_fidelity(pred, ideal):
    p = np.array(list(pred.values()))
    q = np.array(list(ideal.values()))
    return np.sum(np.sqrt(p * q))


def ensure_consistent_states(probs_dict, all_states):
    """Ensure all possible states are present in the probability distribution."""
    # Get the number of qubits from the first state
    n_qubits = len(next(iter(probs_dict.keys())))
    
    # Create a new dictionary with all possible states for this number of qubits
    result = {f"{i:0{n_qubits}b}": 0.0 for i in range(2**n_qubits)}
    
    # Update with actual probabilities
    for state, prob in probs_dict.items():
        clean_state = state.replace(" ", "")
        if clean_state in result:
            result[clean_state] = prob
    
    return result


def print_probability_table(noisy, predicted, ideal):
    """Print a formatted table of probabilities."""
    # Get the number of qubits from the circuit
    n_qubits = len(next(iter(noisy.keys())))
    
    # Filter states to only include those with the correct number of qubits
    noisy_filtered = {k: v for k, v in noisy.items() if len(k) == n_qubits}
    pred_filtered = {k: v for k, v in predicted.items() if len(k) == n_qubits}
    ideal_filtered = {k: v for k, v in ideal.items() if len(k) == n_qubits}
    
    # Get all unique states of correct length
    all_states = sorted(set(list(noisy_filtered.keys()) + 
                          list(pred_filtered.keys()) + 
                          list(ideal_filtered.keys())))
    
    # Print header
    print("\nProbability Distribution Comparison:")
    print("-" * 60)
    print(f"{'State':<15} {'Noisy':<10} {'Predicted':<10} {'Ideal':<10}")
    print("-" * 60)
    
    # Print data rows
    for state in all_states:
        n_val = noisy_filtered.get(state, 0)
        p_val = pred_filtered.get(state, 0)
        i_val = ideal_filtered.get(state, 0)
        
        # Only print states with non-zero probabilities
        if n_val > 0 or p_val > 0 or i_val > 0:
            print(f"{state:<15} {n_val:<10.4f} {p_val:<10.4f} {i_val:<10.4f}")
    print("-" * 60)


def plot_probability_distribution(noisy, predicted, ideal, title):
    """Plot probability distributions for comparison."""
    # Get the number of qubits from the circuit
    n_qubits = len(next(iter(noisy.keys())))
    
    # Filter states to only include those with the correct number of qubits
    noisy_filtered = {k: v for k, v in noisy.items() if len(k) == n_qubits}
    pred_filtered = {k: v for k, v in predicted.items() if len(k) == n_qubits}
    ideal_filtered = {k: v for k, v in ideal.items() if len(k) == n_qubits}
    
    # Get all unique states of correct length
    all_states = sorted(set(list(noisy_filtered.keys()) + 
                          list(pred_filtered.keys()) + 
                          list(ideal_filtered.keys())))
    
    plt.figure(figsize=(15, 6))
    
    # Prepare data
    noisy_probs = [noisy_filtered.get(state, 0) for state in all_states]
    predicted_probs = [pred_filtered.get(state, 0) for state in all_states]
    ideal_probs = [ideal_filtered.get(state, 0) for state in all_states]
    
    # Plot
    x = range(len(all_states))
    width = 0.25
    
    plt.bar([i - width for i in x], noisy_probs, width, label='Noisy', alpha=0.7)
    plt.bar(x, predicted_probs, width, label='Predicted', alpha=0.7)
    plt.bar([i + width for i in x], ideal_probs, width, label='Ideal', alpha=0.7)
    
    plt.title(title)
    plt.xlabel('Quantum States')
    plt.ylabel('Probability')
    plt.xticks(x, all_states, rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig('probability_distribution.png')
    plt.close()


def calculate_metrics(noisy, predicted, ideal):
    """Calculate and print performance metrics."""
    # Get the number of qubits from the circuit
    n_qubits = len(next(iter(noisy.keys())))
    
    # Filter states to only include those with the correct number of qubits
    noisy_filtered = {k: v for k, v in noisy.items() if len(k) == n_qubits}
    pred_filtered = {k: v for k, v in predicted.items() if len(k) == n_qubits}
    ideal_filtered = {k: v for k, v in ideal.items() if len(k) == n_qubits}
    
    # Get all unique states of correct length
    all_states = sorted(set(list(noisy_filtered.keys()) + 
                          list(pred_filtered.keys()) + 
                          list(ideal_filtered.keys())))
    
    # Convert to numpy arrays with consistent ordering
    noisy_arr = np.array([noisy_filtered.get(state, 0) for state in all_states])
    pred_arr = np.array([pred_filtered.get(state, 0) for state in all_states])
    ideal_arr = np.array([ideal_filtered.get(state, 0) for state in all_states])
    
    # Calculate metrics
    noisy_mse = mean_squared_error(ideal_arr, noisy_arr)
    pred_mse = mean_squared_error(ideal_arr, pred_arr)
    
    # Calculate fidelity
    noisy_fidelity = np.sum(np.sqrt(noisy_arr * ideal_arr))
    pred_fidelity = np.sum(np.sqrt(pred_arr * ideal_arr))
    
    print("\nPerformance Metrics:")
    print("-" * 40)
    print(f"Number of states analyzed: {len(all_states)}")
    print(f"Mean Squared Error (Noisy): {noisy_mse:.6f}")
    print(f"Mean Squared Error (Predicted): {pred_mse:.6f}")
    print(f"Fidelity (Noisy): {noisy_fidelity:.4f}")
    print(f"Fidelity (Predicted): {pred_fidelity:.4f}")
    
    # Calculate improvements only if noisy_mse is not zero
    if noisy_mse > 0:
        mse_improvement = ((noisy_mse - pred_mse) / noisy_mse * 100)
        print(f"Improvement in MSE: {mse_improvement:.2f}%")
    else:
        print("Improvement in MSE: N/A (Noisy MSE is zero)")
    
    if noisy_fidelity > 0:
        fidelity_improvement = ((pred_fidelity - noisy_fidelity) / noisy_fidelity * 100)
        print(f"Improvement in Fidelity: {fidelity_improvement:.2f}%")
    else:
        print("Improvement in Fidelity: N/A (Noisy Fidelity is zero)")
    print("-" * 40)


def main():
    # Get all possible states for up to 5 qubits
    all_states = get_all_possible_states(5)
    
    data, noise = [], create_noise_model()
    print("Generating and simulating circuits...")
    
    for i in range(200):
        try:
            nq = random.randint(2, 5)
            qc, counts = create_random_circuit(nq)
            feats = get_circuit_features(qc, counts)
            
            # Simulate and ensure consistent states
            ideal = simulate_circuit(qc)
            noisy = simulate_circuit(qc, noise)
            
            # Ensure all possible states are present
            ideal = ensure_consistent_states(ideal, all_states)
            noisy = ensure_consistent_states(noisy, all_states)
            
            row = feats.copy()
            row.update({f'noisy_{k}': v for k, v in noisy.items()})
            row.update({f'ideal_{k}': v for k, v in ideal.items()})
            data.append(row)
            
            if (i+1) % 20 == 0:
                print(f"{i+1}/200 done")
        except Exception as e:
            print(f"Error in circuit {i+1}: {str(e)}")
            continue
    
    if not data:
        print("No valid circuits were generated. Exiting.")
        return
        
    df = pd.DataFrame(data)
    
    # Check for and handle any NaN values
    if df.isna().any().any():
        print("Warning: NaN values found in data. Filling with 0.")
        df = df.fillna(0)
    
    df.to_csv('training_data.csv', index=False)
    print("Dataset saved.")
    
    feats_cols = ['num_qubits', 'depth', 'H_count', 'CNOT_count', 'RX_count', 'RY_count', 'gate_density']
    noisy_cols = [c for c in df.columns if c.startswith('noisy_')]
    ideal_cols = [c for c in df.columns if c.startswith('ideal_')]
    
    X = df[feats_cols + noisy_cols]
    y = df[ideal_cols]
    
    # Verify no NaN values before training
    if X.isna().any().any() or y.isna().any().any():
        print("Error: NaN values found in training data. Exiting.")
        return
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training RF...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    print("Training MLP...")
    mlp = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    mlp.fit(X_train, y_train)
    
    rfp = rf.predict(X_test)
    mlpp = mlp.predict(X_test)
    
    print("RF MSE:", mean_squared_error(y_test, rfp))
    print("MLP MSE:", mean_squared_error(y_test, mlpp))
    
    # Compare algorithms and print which one is better
    rf_mse = mean_squared_error(y_test, rfp)
    mlp_mse = mean_squared_error(y_test, mlpp)
    print("\nAlgorithm Comparison:")
    print("-" * 40)
    if rf_mse < mlp_mse:
        print("Random Forest performs better with lower MSE.")
        print("Reason: Random Forest is better suited for this task because:")
        print("1. It handles non-linear relationships well")
        print("2. It's more robust to noise in the data")
        print("3. It can capture complex interactions between circuit features")
    else:
        print("MLP performs better with lower MSE.")
        print("Reason: MLP performs better because:")
        print("1. It can learn complex non-linear patterns in the quantum circuit data")
        print("2. It's particularly good at finding patterns in high-dimensional data")
        print("3. It can adapt to the specific noise patterns in quantum circuits")
    print("-" * 40)
    
    # Test on new circuit
    print("\nTesting on new circuit...")
    nq = random.randint(2, 5)
    qc, counts = create_random_circuit(nq)
    feats = get_circuit_features(qc, counts)
    
    # Simulate the circuit
    noisy = simulate_circuit(qc, noise)
    ideal = simulate_circuit(qc)
    
    # Ensure consistent states for new circuit
    noisy = ensure_consistent_states(noisy, all_states)
    ideal = ensure_consistent_states(ideal, all_states)
    
    # Create input DataFrame with the same columns as training data
    test_input = pd.DataFrame(columns=X.columns)
    test_input.loc[0] = {**feats, **{f'noisy_{k}': v for k, v in noisy.items()}}
    test_input = test_input.fillna(0)
    
    # Get predictions
    pr = rf.predict(test_input)[0]
    
    # Create predicted dictionary with proper state mapping
    predicted = {}
    for i, col in enumerate(ideal_cols):
        state = col.replace('ideal_', '')
        predicted[state] = max(0, pr[i])  # Ensure non-negative probabilities
    
    # Normalize predicted probabilities
    total = sum(predicted.values())
    if total > 0:
        predicted = {k: v/total for k, v in predicted.items()}
    
    # Print circuit information
    print("\nCircuit Information:")
    print("-" * 40)
    print(f"Number of qubits: {nq}")
    print(f"Circuit depth: {feats['depth']}")
    print(f"Gate counts: H={feats['H_count']}, CNOT={feats['CNOT_count']}, "
          f"RX={feats['RX_count']}, RY={feats['RY_count']}")
    print("-" * 40)
    
    # Print probability distributions
    print_probability_table(noisy, predicted, ideal)
    
    # Calculate and print metrics
    calculate_metrics(noisy, predicted, ideal)
    
    # Plot probability distributions
    plot_probability_distribution(
        noisy,
        predicted,
        ideal,
        f"Probability Distribution for {nq}-qubit Circuit"
    )
    print("\nPlot saved as 'probability_distribution.png'")

if __name__ == '__main__':
    main()
