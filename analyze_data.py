import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data with robust handling
df = pd.read_csv('data.csv')

# FIX 1: If header is malformed (single column name)
if len(df.columns) == 1:
    header_string = df.columns[0]
    column_names = header_string.replace('"', '').split(',')
    df = pd.read_csv('data.csv', names=column_names, skiprows=1)
    print(f"✅ Fixed malformed header.")

# FIX 2: Convert columns to correct data types
# Numeric columns
df['word_count'] = pd.to_numeric(df['word_count'], errors='coerce')
df['actual_days'] = pd.to_numeric(df['actual_days'], errors='coerce')
df['on_time'] = pd.to_numeric(df['on_time'], errors='coerce')

# String/Category columns
df['vendor'] = df['vendor'].astype(str).str.strip()
df['language_pair'] = df['language_pair'].astype(str).str.strip()
df['project_type'] = df['project_type'].astype(str).str.strip()
df['urgency'] = df['urgency'].astype(str).str.strip()

# Remove any rows with NaN in critical columns
df = df.dropna(subset=['on_time', 'word_count', 'vendor'])

print(f"\n=== DATA OVERVIEW ===")
print(f"Total Projects: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"\nData types after conversion:")
print(df.dtypes)

# 1. On-Time Delivery Rate
print(f"\n=== ON-TIME DELIVERY RATE ===")
on_time_rate = df['on_time'].mean() * 100
print(f"Overall: {on_time_rate:.1f}%")

# 2. Breakdown by Vendor
print("\n=== VENDOR PERFORMANCE ===")
vendor_stats = df.groupby('vendor').agg({
    'on_time': ['count', 'mean'],
    'actual_days': 'mean'
}).round(2)
vendor_stats.columns = ['Total_Projects', 'On_Time_Rate', 'Avg_Days']
vendor_stats['On_Time_Rate'] = vendor_stats['On_Time_Rate'] * 100
print(vendor_stats.sort_values('On_Time_Rate', ascending=False))

# 3. Impact of Urgency
print("\n=== URGENCY IMPACT ===")
if len(df['urgency'].unique()) > 0:
    urgency_stats = df.groupby('urgency')['on_time'].mean() * 100
    print(urgency_stats)
else:
    print("No urgency data available.")

# 4. Word Count vs. On-Time (Visual)
plt.figure(figsize=(10, 4))

# Check that we have both 0 and 1 values before plotting
if df['on_time'].nunique() >= 2:
    sns.boxplot(data=df, x='on_time', y='word_count')
    plt.xticks([0, 1], ['Delayed', 'On Time'])
    plt.title('Word Count Distribution by On-Time Status')
    plt.ylabel('Word Count')
    plt.tight_layout()
    plt.savefig('wordcount_vs_ontime.png')
    print("\n✅ Chart saved as 'wordcount_vs_ontime.png'")
else:
    print("\n⚠️ Skipping chart - need both delayed and on-time projects to compare.")

# 5. Language Pair Performance
print("\n=== LANGUAGE PAIR PERFORMANCE ===")
lang_stats = df.groupby('language_pair')['on_time'].agg(['count', 'mean'])
lang_stats['mean'] = lang_stats['mean'] * 100
lang_stats.columns = ['Count', 'On_Time_Rate']
print(lang_stats.sort_values('On_Time_Rate', ascending=False))

# 6. Quick Summary for You
print("\n=== SUMMARY STATISTICS ===")
print(f"Average word count: {df['word_count'].mean():.0f}")
print(f"Average project duration: {df['actual_days'].mean():.1f} days")
print(f"Number of vendors: {df['vendor'].nunique()}")
print(f"Number of language pairs: {df['language_pair'].nunique()}")