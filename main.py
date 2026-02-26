import pandas as pd

import os
from google import genai

file_name = 'missile_attacks_daily.csv'
try:
    df = pd.read_csv(file_name)
    print(f"\nФайл '{file_name}' завантажено")
    print(df)
except FileNotFoundError:
    print(f"\nПомилка: Файл '{file_name}' не знайдено.")
    exit()

print("\n--- Перші 20 рядків ---")
print(df.head(20))

print("\n--- Форма датасету (рядки, колонки) ---")
print(df.shape)

print("\n--- Інформація про колонки та типи даних ---")
df.info()

print("\n--- Описова статистика числових колонок ---")
print(df.describe())

print("\n--- Кількість унікальних значень у кожній колонці ---")
print(df.nunique())

print("\n--- Колонка з найменшою кількістю унікальних значень ---")
min_unique_column = df.nunique().idxmin()
value_counts = df[min_unique_column].value_counts()
print(f"Колонка: '{min_unique_column}'")
print(value_counts)


if 'launched' in df.columns:
    df['launched'] = df['launched'].astype('Int64')
    print("\n--- Перші 5 значень колонки 'launched' (після конвертації) ---")
    print(df['launched'].head())

print("\n--- Очищення: Видалення колонок (< 30% заповненості) ---")
drop_cols = [col for col in df.columns if df[col].count() < df.shape[0] * 0.3]
df.drop(columns=drop_cols, inplace=True)
print(f"Видалено колонки: {drop_cols}")


def parse_datetime(dt_str):
    dt_str = str(dt_str).strip()
    for fmt in ('%Y-%m-%d %H:%M', '%Y-%m-%d'):
        try:
            return pd.to_datetime(dt_str, format=fmt)
        except:
            continue
    return pd.NaT


print("\n--- Очищення від дублікатів та часових аномалій ---")
if 'time_start' in df.columns and 'time_end' in df.columns:
    df['time_start'] = df['time_start'].apply(parse_datetime)
    df['time_end'] = df['time_end'].apply(parse_datetime)

    initial_rows = df.shape[0]
    df.drop_duplicates(inplace=True)
    df = df[df['time_end'] > df['time_start']].copy()
    df.reset_index(drop=True, inplace=True)
    print(f"Видалено некоректних рядків: {initial_rows - df.shape[0]}")

print("\n--- Рядки, що містять пропущені значення (NaN) ---")
missing_rows = df[df.isnull().any(axis=1)]
print(missing_rows)

print("\n--- Середній відсоток збиття ракет за весь період ---")
if 'launched' in df.columns and 'destroyed' in df.columns:
    df_filtered = df[df["launched"] > 0].copy()
    df_filtered["hit_percent"] = (df_filtered["destroyed"] / df_filtered["launched"]) * 100
    avg_hit_percent = df_filtered["hit_percent"].mean()
    print(f"Результат: {avg_hit_percent:.2f}%")

print("\n--- 7 найпопулярніших моделей за кількістю запусків ---")
if 'model' in df.columns:
    df_clean = df.dropna(subset=["model", "launched"])
    top7_models = df_clean.groupby("model")["launched"].sum().sort_values(ascending=False).head(7)
    print(top7_models)

API_KEY = os.getenv("GEMINI_API_KEY")

if API_KEY:
    try:
        client = genai.Client(api_key=API_KEY)

        data_summary = top7_models.to_string()

        prompt = f"""
        Ти — військовий дата-аналітик. На основі цих даних про обстріли України:
        {data_summary}
        Напиши короткий (до 4 речень) професійний аналітичний висновок українською мовою. 
        Яка зброя є наймасовішою і що це каже про тактику атак?
        """

        print("\nAI аналізує дані...")

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )

        print("\nВИСНОВОК AI-АНАЛІТИКА:")
        print("-" * 40)
        print(response.text)
        print("-" * 40)

    except Exception as e:
        print(f"\nПомилка AI: {e}")
else:
    print("\nAPI-ключ не налаштовано. AI-аналіз пропущено.")