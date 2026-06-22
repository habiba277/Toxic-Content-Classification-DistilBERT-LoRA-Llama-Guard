import sqlite3


conn = sqlite3.connect(
    "database/toxic.db",
    check_same_thread=False
)

cursor = conn.cursor()


cursor.execute("""

CREATE TABLE IF NOT EXISTS history (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    input_text TEXT,

    caption TEXT,

    prediction TEXT

)

""")

conn.commit()


def save_result(input_text, caption, prediction):

    cursor.execute("""

    INSERT INTO history
    (input_text, caption, prediction)

    VALUES (?, ?, ?)

    """, (input_text, caption, prediction))

    conn.commit()