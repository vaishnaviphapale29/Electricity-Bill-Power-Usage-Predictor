import mysql.connector

try:
    connection = mysql.connector.connect(
        host="localhost",
        user="root",
        password="Vaishnavi*2905",
        database="electricity_project"
    )

    if connection.is_connected():
        print("MySQL Database Connected Successfully!")

    cursor = connection.cursor()

    cursor.execute("SELECT DATABASE()")
    result = cursor.fetchone()

    print("Connected Database:", result[0])

except mysql.connector.Error as error:
    print("MySQL Connection Error:", error)

finally:
    if 'connection' in locals() and connection.is_connected():
        cursor.close()
        connection.close()
        print("Database Connection Closed.")