"""3D CNN + Bi-LSTM model for lip-reading recognition."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

from config import (
    NUM_CLASSES, HIDDEN_SIZE, NUM_LSTM_LAYERS, DROPOUT,
    CNN_CHANNELS, LIP_HEIGHT, LIP_WIDTH, MAX_FRAMES
)

logger = logging.getLogger(__name__)


class Conv3DBlock(nn.Module):
    """Single 3D Conv -> BatchNorm -> ReLU -> MaxPool block."""

    def __init__(self, in_ch, out_ch, kernel_size=(3, 5, 5), pool_size=(1, 2, 2)):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size, padding=tuple(k // 2 for k in kernel_size))
        self.bn = nn.BatchNorm3d(out_ch)
        self.pool = nn.MaxPool3d(pool_size)

    def forward(self, x):
        return self.pool(F.relu(self.bn(self.conv(x))))


class LipReadingModel(nn.Module):
    """3D CNN + Bi-LSTM for word-level lip-reading.

    Input:  (batch, 1, T, H, W)  - grayscale lip sequence
    Output: (batch, num_classes) - logits
    """

    def __init__(self, num_classes=NUM_CLASSES, hidden_size=HIDDEN_SIZE,
                 num_lstm=NUM_LSTM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size

        # --- 3D CNN Frontend ---
        channels = [1] + CNN_CHANNELS  # [1, 32, 64, 96, 128]
        self.cnn_blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.cnn_blocks.append(Conv3DBlock(channels[i], channels[i + 1]))

        # Calculate CNN output spatial size
        # Input: (H, W) = (64, 128)
        # After 4 pools of (1,2,2): (64/2^4, 128/2^4) = (4, 8)
        self.cnn_out_h = LIP_HEIGHT // (2 ** len(CNN_CHANNELS))
        self.cnn_out_w = LIP_WIDTH // (2 ** len(CNN_CHANNELS))
        self.cnn_out_ch = CNN_CHANNELS[-1]
        lstm_input_size = self.cnn_out_ch * self.cnn_out_h * self.cnn_out_w

        # --- Bi-LSTM Backend ---
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_lstm,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_lstm > 1 else 0,
        )

        # --- Attention ---
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

        # --- Classifier ---
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """Forward pass.

        Args:
            x: (batch, 1, T, H, W) normalized lip sequence

        Returns:
            logits: (batch, num_classes)
        """
        # 3D CNN
        for cnn in self.cnn_blocks:
            x = cnn(x)  # (B, C, T', H', W')

        # Reshape for LSTM: (B, C, T', H', W') -> (B, T', C*H'*W')
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(b, t, -1)  # (B, T', lstm_input_size)

        # Bi-LSTM
        lstm_out, _ = self.lstm(x)  # (B, T', hidden*2)

        # Attention over time
        attn_weights = self.attention(lstm_out)  # (B, T', 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (B, hidden*2)

        # Classifier
        out = self.dropout(context)
        logits = self.fc(out)

        return logits


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
