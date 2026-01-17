import pandas as pd
import torch
import torch.nn as nn

# Load model
class KAIzenNet(nn.Module):
    def __init__(self, input_dim=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.network(x)

model = KAIzenNet(input_dim=3)
model.load_state_dict(torch.load("models/kaizen_model.pth", map_location=torch.device('cpu')))
model.eval()

df = pd.read_csv("data/processed/items_small.csv")

# Test: Does student state actually matter?
print("=== Testing if Model is Personalized ===\n")

# Pick a random word
test_word = df.sample(1).iloc[0]
print(f"Test word: {test_word['kanji']} ({test_word['meaning']})")
print(f"Complexity: {test_word['complexity']}\n")

# Test with different student states
print("Student State → Model Prediction")
print("-" * 40)

for acc in [0.2, 0.5, 0.8]:
    for seen in [0, 5, 10]:
        feat = torch.FloatTensor([[acc, seen, test_word['complexity']]])
        with torch.no_grad():
            prob = model(feat).item()
        print(f"Acc={acc:.1f}, Seen={seen:2d} → P(correct)={prob:.3f}")

print("\n=== Testing Complexity Impact ===\n")

# Fix student state, vary complexity
acc, seen = 0.5, 5
print(f"Fixed: Acc={acc}, Seen={seen}")
print("Complexity → Model Prediction")
print("-" * 40)

for complexity in [1, 3, 5, 7, 10]:
    feat = torch.FloatTensor([[acc, seen, complexity]])
    with torch.no_grad():
        prob = model(feat).item()
    print(f"Complexity={complexity:2d} → P(correct)={prob:.3f}")
