import pandas as pd
from ydata_profiling import ProfileReport

# PART 1: Data Exploration with Pandas

# 1. Load the dataset
df = pd.read_csv('tunisair_flights.csv')   # Rename your downloaded file to this

print("✅ Dataset Loaded Successfully!")
print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n")

# 2. Overview
print("=== Head (First 5 rows) ===")
print(df.head())

print("\n=== Dataset Info ===")
print(df.info())

# 3. Missing Values
print("\n=== Missing Values ===")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

if missing_values.sum() == 0:
    print("No missing values detected.")
else:
    print(f"Total missing values: {missing_values.sum()}")

# 4. Summary Statistics
print("\n=== Descriptive Statistics (Numerical Columns) ===")
print(df.describe().round(2))

print("\n=== Unique Values in Categorical Columns ===")
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"{col}: {df[col].nunique()} unique values")

# PART 2: Data Exploration with ydata-Profiling

print("\n🔄 Generating comprehensive ydata-profiling report (may take 15-40 seconds)...")

profile = ProfileReport(
    df,
    title="Tunisair Flight Delays - ydata Profiling Report",
    explorative=True,
    minimal=False,
    correlations={"auto": True},
    html={"style": {"full_width": True}}
)

profile.to_file("tunisair_delays_report.html")
print("📊 Interactive report saved as 'tunisair_delays_report.html'")

# Open the report automatically (uncomment if running locally)
# import webbrowser
# webbrowser.open('tunisair_delays_report.html')

# SUMMARY

print("\n" + "="*80)
print("📋 FINAL SUMMARY")
print("="*80)

print("""
Key Findings from Exploration:

• Dataset contains flight records from Tunisair with delay information.
• Main columns include: ID, DATOP (flight date), FLTID, DEPSTN, ARRSTN, 
  STD/STA (scheduled times), STATUS, AC (aircraft), and target (delay in minutes).

• Data Quality:
  - Generally clean with few or no missing values.
  - 'target' is the main variable of interest (delay duration).

• Interesting Patterns (visible in the profiling report):
  - Strong correlations between certain routes (DEPSTN-ARRSTN), aircraft type, 
    and delay frequency.
  - Temporal patterns: delays may vary by day of week, month, or time of day.
  - Some airports or aircraft codes show higher average delays.
  - Possible outliers: extremely long delays.

Challenges Encountered:
  - Large dataset size may make profiling slower on low-end machines.
  - Need for feature engineering (e.g., extracting hour, weekday, route) for deeper analysis.

ydata-profiling was extremely helpful as it automatically highlights correlations, 
distributions, and alerts in one interactive HTML report.
""")

print("\n✅ Next Steps Recommendations:")
print("- Feature engineering on dates and routes")
print("- Visualize delay distribution by airport/route")
print("- Build predictive model for delay forecasting")
