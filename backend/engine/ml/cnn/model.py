"""
Lightweight CNN Model for Image Tampering Detection — IMPROVED VERSION
Architecture:
- 3 Conv Blocks (32, 64, 128 filters)
- BatchNorm + ReLU + MaxPool
- Forensic feature extraction (high-frequency stats)
- Fully Connected (8192+4 → 128) + Dropout(0.5)
- Output: 1 neuron (logits, no sigmoid)

Designed for 64x64 patches — with optional forensic channel support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class TamperingCNN(nn.Module):
    """
    Lightweight CNN for patch-level tampering detection with forensic enhancement
    Input: (batch_size, 3, 64, 64) — RGB patches
    Output: (batch_size, 1) — logits (raw scores, no sigmoid)
    """

    def __init__(self, dropout_rate=0.5, use_forensic=False):
        super(TamperingCNN, self).__init__()
        self.use_forensic = use_forensic

        # Conv Block 1: 3 -> 32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Conv Block 2: 32 -> 64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Conv Block 3: 64 -> 128
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Flattened size after 3 max-poolings: 128 * 8 * 8 = 8192
        self.flatten_size = 128 * 8 * 8
        self.forensic_dim = 4  # [mean_mag, std_mag, max_mag, energy]

        # Fixed Sobel filters for high-frequency gradient computation
        sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

        # Fully Connected layers — input includes forensic features
        self.fc1 = nn.Linear(self.flatten_size + self.forensic_dim, 128)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(128, 1)  # Output logits

    def forward(self, x):
        """
        Forward pass with forensic feature extraction

        Args:
            x: Input tensor (B, 3, 64, 64) — RGB patches

        Returns:
            logits: Output tensor (B, 1) — raw scores (no sigmoid)
        """
        # ============================================
        # CNN Feature Extraction
        # ============================================
        # Block 1
        x = self.conv1(x)          # (B, 32, 64, 64)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)     # (B, 32, 32, 32)

        # Block 2
        x = self.conv2(x)          # (B, 64, 32, 32)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)     # (B, 64, 16, 16)

        # Block 3
        x = self.conv3(x)          # (B, 128, 16, 16)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)     # (B, 128, 8, 8)

        # Flatten CNN features
        cnn_features = x.view(-1, self.flatten_size)  # (B, 8192)

        # ============================================
        # Forensic Feature Extraction (High-Frequency Stats)
        # Computed from original RGB input (x_input) using Sobel gradients
        # ============================================
        if self.use_forensic:
            # Convert RGB to grayscale (standard luminance)
            # Input x is already normalized; we need to denormalize? Not necessary for gradient relative.
            # Use weights: R:0.2989, G:0.5870, B:0.1140
            gray = 0.2989 * x[:, 0, :, :] + 0.5870 * x[:, 1, :, :] + 0.1140 * x[:, 2, :, :]  # (B, 64, 64)

            # Compute gradient magnitude using Sobel
            gray_unsq = gray.unsqueeze(1)  # (B,1,64,64)
            gx = F.conv2d(gray_unsq, self.sobel_x, padding=1)  # (B,1,64,64)
            gy = F.conv2d(gray_unsq, self.sobel_y, padding=1)
            mag = torch.sqrt(gx**2 + gy**2 + 1e-10).squeeze(1)  # (B, 64, 64)

            # Summary statistics
            mean_mag = mag.mean(dim=[1,2])          # (B,)
            std_mag = mag.std(dim=[1,2])            # (B,)
            max_mag = mag.view(mag.size(0), -1).max(dim=1)[0]  # (B,)
            energy = (mag**2).mean(dim=[1,2])       # (B,)

            forensic_features = torch.stack([mean_mag, std_mag, max_mag, energy], dim=1)  # (B,4)
        else:
            # Dummy zero forensic features (won't be used but keeps shape)
            batch_size = x.size(0)
            forensic_features = torch.zeros(batch_size, self.forensic_dim, device=x.device)

        # ============================================
        # Fusion & Classification
        # ============================================
        combined = torch.cat([cnn_features, forensic_features], dim=1)  # (B, 8192+4)

        x = self.fc1(combined)     # (B, 128)
        x = F.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)       # (B, 1) — raw logits
        probs = torch.sigmoid(logits)
        return probs

    def predict_proba(self, x):
        """Return probability [0,1] for binary classification"""
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def predict_patches(self, patches):
        """
        Run inference on a batch of patches (for image-level aggregation)

        Args:
            patches: Tensor (num_patches, 3, 64, 64)

        Returns:
            probabilities: Tensor (num_patches,) in [0,1]
        """
        self.eval()
        with torch.no_grad():
            probs = self.predict_proba(patches).squeeze()
        return probs

def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def model_summary(model: nn.Module) -> str:
    """Generate model summary string"""
    total_params = count_parameters(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = [
        "=" * 60,
        "IMPROVED MODEL ARCHITECTURE SUMMARY",
        "=" * 60,
        str(model),
        "-" * 60,
        f"Total Parameters:          {total_params:,}",
        f"Trainable Parameters:      {trainable_params:,}",
        f"Forensic Features:         {'Enabled' if model.use_forensic else 'Disabled'}",
        "=" * 60
    ]
    return "\n".join(summary)

if __name__ == "__main__":
    # Test model
    model_enabled = TamperingCNN(use_forensic=True)
    print(model_summary(model_enabled))

    # Test forward
    dummy_input = torch.randn(4, 3, 64, 64)
    logits = model_enabled(dummy_input)
    probs = model_enabled.predict_proba(dummy_input)
    print(f"\nInput:  {dummy_input.shape}")
    print(f"Logits: {logits.shape} → range [{logits.min():.4f}, {logits.max():.4f}]")
    print(f"Probs:  {probs.shape} → range [{probs.min():.4f}, {probs.max():.4f}]")

    model_disabled = TamperingCNN(use_forensic=False)
    out = model_disabled(dummy_input)
    print(f"\nNo forensic: {out.shape} — params: {count_parameters(model_disabled):,}")

