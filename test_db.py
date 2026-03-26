import psycopg2

try:
    conn = psycopg2.connect(
        host="localhost",
        port=5433,
        database="testdb",
        user="postgres",
        password="Saidakbar2003"
    )
    cursor = conn.cursor()
    cursor.execute("SELECT version();")
    version = cursor.fetchone()
    print("✅ Ulanish muvaffaqiyatli!")
    print(f"PostgreSQL versiyasi: {version[0]}")
    cursor.close()
    conn.close()
except Exception as e:
    print(f"❌ Xato: {e}")