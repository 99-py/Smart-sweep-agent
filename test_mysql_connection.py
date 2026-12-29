import os
import sys
from urllib.parse import unquote, urlsplit
import pymysql
from dotenv import load_dotenv

# Windows GBK terminal fix
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

url = os.getenv("DATABASE_URL", "")
if url.startswith("sqlite"):
    print(f"DATABASE_URL is configured for SQLite mode: {url}")
    sys.exit(0)

if not url:
    print("DATABASE_URL is empty. Please configure it in .env.")
    sys.exit(1)

parsed = urlsplit(url)
if not parsed.scheme.startswith("mysql"):
    print(f"Unsupported scheme for MySQL connection check: {parsed.scheme}")
    sys.exit(1)

user = unquote(parsed.username or "")
password = unquote(parsed.password or "")
host = parsed.hostname or "localhost"
port = parsed.port or 3306
database = parsed.path.lstrip("/")

if not user or not database:
    print("Failed to parse required user or database name from DATABASE_URL.")
    sys.exit(1)

print(f"host={host}  port={port}  user={user}  database={database}")
print()

print("--- Step 1: connect to MySQL server (no db) ---")
try:
    conn = pymysql.connect(host=host, port=port, user=user, password=password)
    print("MySQL server connection: OK")
except pymysql.err.OperationalError as e:
    print("MySQL server connection FAILED:", e)
    print()
    print("Possible causes:")
    print("  1. MySQL service is not running")
    print("  2. Wrong username or password")
    print("  3. Wrong host or port")
    sys.exit(1)

print()
print("--- Step 2: check if database exists ---")
cursor = conn.cursor()
try:
    cursor.execute("SHOW DATABASES")
    databases = [row[0] for row in cursor.fetchall()]

    if database in databases:
        print(f"Database '{database}': EXISTS")
        cursor.execute(f"USE `{database}`")
        cursor.execute("SHOW TABLES")
        tables = [row[0] for row in cursor.fetchall()]
        if tables:
            print(f"Tables already created: {', '.join(tables)}")
        else:
            print(f"Database '{database}' exists but has NO tables yet.")
            print("-> Start FastAPI service and tables will be created automatically.")
    else:
        print(f"Database '{database}': NOT FOUND")
        print(f"Existing databases: {', '.join(databases)}")
        print()
        print("Creating database now...")
        cursor.execute(
            f"CREATE DATABASE `{database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        print(f"Database '{database}' created successfully.")
        print("-> Now start FastAPI service and tables will be created automatically.")
finally:
    cursor.close()
    conn.close()
