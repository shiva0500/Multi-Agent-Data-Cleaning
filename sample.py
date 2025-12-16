import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()

# Set random seed for reproducibility
np.random.seed(42)

# Number of rows
n = 100000

data = {
    "Name": [fake.name() if random.random() > 0.05 else None for _ in range(n)],
    "Age": [random.choice([random.randint(18, 70), None]) for _ in range(n)],
    "Email": [fake.email() if random.random() > 0.1 else fake.user_name() for _ in range(n)],
    "Phone": [fake.phone_number() if random.random() > 0.2 else None for _ in range(n)],
    "JoinDate": [fake.date_between(start_date='-5y', end_date='today') if random.random() > 0.1 else None for _ in range(n)],
    "Salary": [random.choice([round(random.uniform(25000, 120000),2), None, "-1000"]) for _ in range(n)],
    "Department": [random.choice(["HR", "Finance", "IT", "Marketing", "Sales", None]) for _ in range(n)],
    "Product": [random.choice(["Laptop", "Phone", "Tablet", "Monitor", None]) for _ in range(n)],
    "Price": [random.choice([round(random.uniform(50, 2000),2), None, "$500"]) for _ in range(n)],
    "TransactionDate": [fake.date_between(start_date='-2y', end_date='today') if random.random() > 0.15 else None for _ in range(n)],
    "CardNumber": [fake.credit_card_number() if random.random() > 0.2 else None for _ in range(n)],
    "Review": [random.choice([fake.sentence(), None]) for _ in range(n)]
}

df = pd.DataFrame(data)

# Shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
df.to_csv("sample_test_dataset.csv", index=False)
print("Sample test dataset generated: sample_test_dataset.csv")
