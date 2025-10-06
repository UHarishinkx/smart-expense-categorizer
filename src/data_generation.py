"""
Data Generation Module for Smart Expense Categorizer
Generates realistic Indian transaction SMS samples for training the classifier
"""

import pandas as pd
import random
import re

# Set seed for reproducibility
random.seed(42)

class TransactionDataGenerator:
    """
    Generates synthetic transaction data mimicking real Indian SMS patterns
    """

    def __init__(self):
        # Define merchant patterns for each category
        # Structure: {category: [(merchant_name, probability_weight), ...]}
        self.merchants = {
            'Food': [
                ('Swiggy', 30), ('Zomato', 30), ('Dominos', 15),
                ('McDonalds', 10), ('KFC', 8), ('Pizza Hut', 7),
                ('Subway', 5), ('Starbucks', 5), ('Chai Point', 3),
                ('Haldirams', 3), ('Bikanervala', 2), ('Food Court', 2)
            ],
            'Travel': [
                ('Uber', 25), ('Ola', 25), ('Rapido', 15),
                ('IRCTC', 15), ('IndiGo', 10), ('SpiceJet', 5),
                ('RedBus', 3), ('MakeMyTrip', 2)
            ],
            'Shopping': [
                ('Amazon', 25), ('Flipkart', 25), ('Myntra', 15),
                ('Ajio', 10), ('Nykaa', 8), ('BigBasket', 7),
                ('Reliance Digital', 5), ('Croma', 3), ('DMart', 2)
            ],
            'Entertainment': [
                ('BookMyShow', 30), ('Netflix', 20), ('Amazon Prime', 15),
                ('Hotstar', 15), ('Spotify', 10), ('YouTube Premium', 5),
                ('PVR Cinemas', 3), ('INOX', 2)
            ],
            'Bills': [
                ('Electricity Bill', 20), ('Mobile Recharge', 20), ('DTH Recharge', 15),
                ('Broadband Bill', 15), ('Water Bill', 10), ('Gas Cylinder', 10),
                ('Jio Recharge', 5), ('Airtel Recharge', 5)
            ],
            'Healthcare': [
                ('Apollo Pharmacy', 25), ('Medlife', 20), ('PharmEasy', 20),
                ('1mg', 15), ('Apollo Hospital', 10), ('Max Hospital', 5),
                ('Lab Test', 3), ('Doctor Consultation', 2)
            ],
            'Education': [
                ('Udemy', 20), ('Coursera', 15), ('School Fees', 15),
                ('College Fees', 15), ('Book Purchase', 10), ('Stationery', 10),
                ('Unacademy', 8), ('Byju', 7)
            ],
            'Other': [
                ('ATM Withdrawal', 30), ('Bank Transfer', 25), ('Petrol Pump', 20),
                ('Grocery Store', 15), ('Salon', 5), ('Gym Membership', 3),
                ('Insurance Premium', 2)
            ]
        }

        # Define realistic amount ranges for each category (min, max)
        self.amount_ranges = {
            'Food': (50, 800),
            'Travel': (30, 2500),
            'Shopping': (200, 5000),
            'Entertainment': (99, 1500),
            'Bills': (100, 3000),
            'Healthcare': (150, 2000),
            'Education': (500, 15000),
            'Other': (100, 5000)
        }

        # SMS templates to create realistic variations
        self.sms_templates = [
            "{merchant} Rs {amount} debited",
            "Payment of Rs {amount} to {merchant} successful",
            "{merchant} transaction Rs {amount}",
            "Paid Rs {amount} at {merchant}",
            "Rs {amount} spent at {merchant}",
            "{merchant} - Rs {amount} charged",
            "You paid {merchant} Rs {amount}",
            "Debit: {merchant} Rs {amount}",
            "{merchant} payment Rs {amount} completed",
            "Rs {amount} paid to {merchant} via UPI"
        ]

    def generate_transaction(self, category):
        """
        Generate a single transaction for the specified category

        Parameters:
        category (str): The expense category

        Returns:
        tuple: (transaction_text, amount, category)
        """
        # Select merchant based on weighted probability
        merchants_list = self.merchants[category]
        merchant_names, weights = zip(*merchants_list)
        merchant = random.choices(merchant_names, weights=weights, k=1)[0]

        # Generate realistic amount within category range
        min_amt, max_amt = self.amount_ranges[category]
        # Add some randomness: 80% normal range, 20% slightly outside
        if random.random() < 0.8:
            amount = random.randint(min_amt, max_amt)
        else:
            amount = random.randint(int(min_amt * 0.7), int(max_amt * 1.3))

        # Round to nearest 10 or 50 for realism (people rarely pay exact amounts)
        if random.random() < 0.7:
            amount = round(amount / 10) * 10

        # Select random SMS template
        template = random.choice(self.sms_templates)
        transaction_text = template.format(merchant=merchant, amount=amount)

        return transaction_text, amount, category

    def generate_dataset(self, num_samples=100, balanced=True):
        """
        Generate complete dataset with multiple transactions

        Parameters:
        num_samples (int): Total number of samples to generate
        balanced (bool): Whether to balance samples across categories

        Returns:
        pd.DataFrame: Dataset with columns [text, amount, category]
        """
        transactions = []
        categories = list(self.merchants.keys())

        if balanced:
            # Distribute samples evenly across categories
            samples_per_category = num_samples // len(categories)
            remainder = num_samples % len(categories)

            for category in categories:
                num_cat_samples = samples_per_category
                # Distribute remainder to random categories
                if remainder > 0 and random.random() < 0.5:
                    num_cat_samples += 1
                    remainder -= 1

                for _ in range(num_cat_samples):
                    text, amount, cat = self.generate_transaction(category)
                    transactions.append({
                        'text': text,
                        'amount': amount,
                        'category': cat
                    })
        else:
            # Random distribution
            for _ in range(num_samples):
                category = random.choice(categories)
                text, amount, cat = self.generate_transaction(category)
                transactions.append({
                    'text': text,
                    'amount': amount,
                    'category': cat
                })

        # Shuffle the dataset
        random.shuffle(transactions)

        return pd.DataFrame(transactions)

    def add_noise_variations(self, df, noise_ratio=0.1):
        """
        Add realistic noise and variations to make data more realistic
        - Typos in merchant names
        - Extra spaces
        - Case variations

        Parameters:
        df (pd.DataFrame): Original dataset
        noise_ratio (float): Proportion of samples to add noise to

        Returns:
        pd.DataFrame: Dataset with noise added
        """
        df_copy = df.copy()
        num_noise_samples = int(len(df) * noise_ratio)
        noise_indices = random.sample(range(len(df)), num_noise_samples)

        for idx in noise_indices:
            text = df_copy.at[idx, 'text']

            # Apply random noise type
            noise_type = random.choice(['extra_space', 'case_variation', 'minor_typo'])

            if noise_type == 'extra_space':
                # Add extra spaces randomly
                text = re.sub(r' ', '  ', text, count=random.randint(1, 2))
            elif noise_type == 'case_variation':
                # Random case changes
                text = text.upper() if random.random() < 0.5 else text.lower()
            elif noise_type == 'minor_typo':
                # Simple character substitution (very minor)
                if len(text) > 10:
                    pos = random.randint(0, len(text) - 1)
                    text = text[:pos] + text[pos].upper() + text[pos+1:]

            df_copy.at[idx, 'text'] = text

        return df_copy


def main():
    """
    Main function to generate and save the dataset
    """
    print("Generating transaction dataset...")

    # Initialize generator
    generator = TransactionDataGenerator()

    # Generate 100 balanced samples
    df = generator.generate_dataset(num_samples=100, balanced=True)

    # Add some realistic noise to 10% of samples
    df = generator.add_noise_variations(df, noise_ratio=0.1)

    # Display statistics
    print(f"\nDataset Statistics:")
    print(f"Total samples: {len(df)}")
    print(f"\nCategory distribution:")
    print(df['category'].value_counts().sort_index())
    print(f"\nAmount statistics:")
    print(df['amount'].describe())

    # Save to CSV
    output_path = '../data/transaction_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"\nDataset saved to {output_path}")

    # Display sample transactions
    print("\nSample transactions:")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
