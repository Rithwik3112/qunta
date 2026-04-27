import pennylane as qml
import torch
import torch.nn as nn
import numpy as np

class VQC(nn.Module):
    def __init__(self, n_features, n_qubits=3, n_layers=2):
        super(VQC, self).__init__()
        self.n_features = n_features
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # We need a linear layer to project features to n_qubits if n_features != n_qubits
        self.feature_proj = nn.Linear(n_features, n_qubits) if n_features != n_qubits else nn.Identity()
        
        # Initialize quantum device
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        
        # Define the QNode
        @qml.qnode(self.dev, interface="torch", diff_method="parameter-shift")
        def qnode(inputs, weights):
            # Angle Encoding
            qml.AngleEmbedding(inputs, wires=range(self.n_qubits), rotation='Y')
                
            # Variational layers
            for layer in range(self.n_layers):
                for i in range(self.n_qubits):
                    qml.RY(weights[layer, i], wires=i)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
                
            # Measurement
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
            
        self.qnode = qnode
        
        # Initialize weights for the variational circuit
        weight_shapes = {"weights": (self.n_layers, self.n_qubits)}
        self.qlayer = qml.qnn.TorchLayer(self.qnode, weight_shapes)
        
        # Final logistic head
        self.logistic_head = nn.Linear(self.n_qubits, 1)

    def forward(self, x):
        # Project features to match number of qubits
        x_proj = self.feature_proj(x)
        
        # Normalize to [-pi, pi] for angle encoding (optional but recommended)
        x_proj = torch.tanh(x_proj) * np.pi
        
        # Pass through quantum layer sequentially to support parameter-shift gradients
        q_out = torch.stack([self.qlayer(xi) for xi in x_proj])
        
        # Pass through logistic head
        logits = self.logistic_head(q_out)
        return torch.sigmoid(logits)
