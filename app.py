from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_from_directory, session, jsonify
)

import os
import re
import sqlite3
import numpy as np
import tensorflow as tf

from datetime import datetime, date
from functools import wraps
from PIL import Image

from werkzeug.utils import secure_filename
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "ecobasketai-development-secret"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.path.join(
    BASE_DIR, "database", "ecobasket.db"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "ai", "models", "fruit_model.keras"
)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

IMG_SIZE = 128

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# AI MODEL CATEGORIES
# ==========================================

categories = [
    "FreshApple",
    "FreshBanana",
    "FreshGrape",
    "FreshGuava",
    "FreshJujube",
    "FreshOrange",
    "FreshPomegranate",
    "FreshStrawberry",
    "RottenApple",
    "RottenBanana",
    "RottenGrape",
    "RottenGuava",
    "RottenJujube",
    "RottenOrange",
    "RottenPomegranate",
    "RottenStrawberry"
]


# ==========================================
# FRUIT STORAGE RECOMMENDATIONS
# ==========================================

fruit_recommendations = {
    "apple": {
        "fresh": "Store apples in the refrigerator to maintain freshness.",
        "rotten": "Do not consume fruit showing signs of spoilage. Discard it."
    },
    "banana": {
        "fresh": "Keep bananas at room temperature until ripe. Refrigerate ripe bananas if needed.",
        "rotten": "Discard bananas showing mould or signs of spoilage."
    },
    "grape": {
        "fresh": "Store grapes unwashed in a ventilated container inside the refrigerator.",
        "rotten": "Discard grapes showing mould or unusual softness."
    },
    "guava": {
        "fresh": "Keep unripe guavas at room temperature. Refrigerate ripe guavas.",
        "rotten": "Avoid consuming guavas showing signs of spoilage."
    },
    "jujube": {
        "fresh": "Store fresh jujubes in a cool place or refrigerator.",
        "rotten": "Discard jujubes showing mould or spoilage."
    },
    "orange": {
        "fresh": "Store oranges in a cool, dry place or refrigerate them.",
        "rotten": "Discard oranges showing mould or decay."
    },
    "pomegranate": {
        "fresh": "Store whole pomegranates in a cool place or refrigerator.",
        "rotten": "Do not consume pomegranates showing signs of spoilage."
    },
    "strawberry": {
        "fresh": "Refrigerate strawberries and wash them just before eating.",
        "rotten": "Discard strawberries with mould or signs of spoilage."
    }
}


def get_fruit_recommendation(fruit_name, freshness):

    fruit = fruit_name.strip().lower()

    recommendation = fruit_recommendations.get(
        fruit,
        {
            "fresh": "Store the fruit in a cool and suitable place.",
            "rotten": "Avoid consuming fruit showing signs of spoilage."
        }
    )

    if freshness.upper() == "FRESH":
        return recommendation["fresh"]

    return recommendation["rotten"]


# ==========================================
# LOAD AI MODEL
# ==========================================

model = None

try:

    if os.path.exists(MODEL_PATH):

        model = tf.keras.models.load_model(MODEL_PATH)

        if model.output_shape[-1] != len(categories):
            raise ValueError(
                "Model output does not match categories."
            )

        print("EcoBasket AI Model Loaded Successfully!")

    else:

        print("WARNING: AI model file not found.")

except Exception as e:

    print("Error loading AI model:", e)


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_db_connection():

    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# ==========================================
# INITIAL PRODUCT CATALOGUE
# ==========================================

def insert_initial_products(conn):

    product_count = conn.execute(
        "SELECT COUNT(*) AS total FROM products"
    ).fetchone()["total"]

    if product_count > 0:
        return

    products = [

        ("Apple", "Fruits", 120, "Fresh red apples", "🍎", 100),
        ("Banana", "Fruits", 50, "Fresh ripe bananas", "🍌", 100),
        ("Orange", "Fruits", 80, "Juicy fresh oranges", "🍊", 100),
        ("Grapes", "Fruits", 90, "Sweet green grapes", "🍇", 100),

        ("Tomato", "Vegetables", 35, "Fresh tomatoes", "🍅", 100),
        ("Carrot", "Vegetables", 45, "Fresh carrots", "🥕", 100),
        ("Potato", "Vegetables", 30, "Farm fresh potatoes", "🥔", 100),
        ("Onion", "Vegetables", 40, "Fresh onions", "🧅", 100),

        ("Milk", "Dairy", 30, "Fresh milk 500ml", "🥛", 100),
        ("Cheese", "Dairy", 120, "Creamy cheese", "🧀", 50),
        ("Butter", "Dairy", 55, "Fresh dairy butter", "🧈", 50),
        ("Curd", "Dairy", 35, "Fresh curd", "🥣", 100),

        ("Bread", "Bakery", 40, "Fresh bread loaf", "🍞", 50),
        ("Cake", "Bakery", 150, "Delicious fresh cake", "🍰", 30),
        ("Cookies", "Bakery", 60, "Crunchy cookies", "🍪", 50),

        ("Chips", "Snacks", 20, "Crispy potato chips", "🍟", 100),
        ("Popcorn", "Snacks", 40, "Crunchy popcorn", "🍿", 50),
        ("Chocolate", "Snacks", 50, "Delicious chocolate", "🍫", 100),

        ("Orange Juice", "Beverages", 60, "Fresh orange juice", "🧃", 50),
        ("Water Bottle", "Beverages", 20, "Drinking water", "💧", 100)
    ]

    conn.executemany("""
        INSERT INTO products
        (name, category, price, description, image, stock)
        VALUES (?, ?, ?, ?, ?, ?)
    """, products)

    print("Initial shopping products inserted successfully!")


# ==========================================
# INITIALIZE DATABASE
# ==========================================

def initialize_database():

    conn = get_db_connection()

    try:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                phone TEXT NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS groceries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL DEFAULT '',
                item_name TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT '',
                quantity INTEGER NOT NULL DEFAULT 1,
                unit TEXT DEFAULT 'items',
                purchase_date TEXT,
                expiry_date TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                user_id INTEGER REFERENCES users(id)
            )
        """)

        columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(groceries)"
            ).fetchall()
        }

        required_columns = {
            "name": "TEXT NOT NULL DEFAULT ''",
            "item_name": "TEXT NOT NULL DEFAULT ''",
            "category": "TEXT NOT NULL DEFAULT ''",
            "quantity": "INTEGER NOT NULL DEFAULT 1",
            "unit": "TEXT DEFAULT 'items'",
            "purchase_date": "TEXT",
            "expiry_date": "TEXT NOT NULL DEFAULT ''",
            "created_at": "TIMESTAMP",
            "user_id": "INTEGER REFERENCES users(id)"
        }

        for column, definition in required_columns.items():

            if column not in columns:

                conn.execute(
                    f"ALTER TABLE groceries ADD COLUMN "
                    f"{column} {definition}"
                )

        conn.execute("""
            UPDATE groceries
            SET name = item_name
            WHERE (name IS NULL OR name = '')
            AND item_name IS NOT NULL
            AND item_name != ''
        """)

        conn.execute("""
            UPDATE groceries
            SET item_name = name
            WHERE (item_name IS NULL OR item_name = '')
            AND name IS NOT NULL
            AND name != ''
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_groceries_user_id
            ON groceries(user_id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                price REAL NOT NULL CHECK(price >= 0),
                description TEXT,
                image TEXT,
                stock INTEGER DEFAULT 100 CHECK(stock >= 0),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_products_category
            ON products(category)
        """)

        insert_initial_products(conn)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS cart_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY(user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE,

                FOREIGN KEY(product_id)
                    REFERENCES products(id)
                    ON DELETE CASCADE,

                UNIQUE(user_id, product_id),
                CHECK(quantity > 0)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_cart_user_id
            ON cart_items(user_id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                customer_name TEXT NOT NULL,
                phone TEXT NOT NULL,
                address TEXT NOT NULL,
                payment_method TEXT NOT NULL,
                payment_status TEXT DEFAULT 'Pending',
                order_status TEXT DEFAULT 'Placed',
                total_amount REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY(user_id)
                    REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS order_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id INTEGER NOT NULL,
                product_id INTEGER,
                product_name TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                price REAL NOT NULL,

                FOREIGN KEY(order_id)
                    REFERENCES orders(id)
            )
        """)

        conn.commit()

        print("EcoBasket SQLite Database Initialized Successfully!")

    except Exception as e:

        conn.rollback()
        print("Database Initialization Error:", e)
        raise

    finally:

        conn.close()


_database_initialized = False


@app.before_request
def ensure_database_initialized():

    global _database_initialized

    if not _database_initialized:

        initialize_database()
        _database_initialized = True


# ==========================================
# LOGIN REQUIRED
# ==========================================

def login_required(route_function):

    @wraps(route_function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:

            flash("Please login to access this page.")

            return redirect(url_for("login"))

        return route_function(*args, **kwargs)

    return wrapper


# ==========================================
# EXPIRY STATUS
# ==========================================

def get_expiry_status(expiry_date):

    try:

        expiry = datetime.strptime(
            expiry_date, "%Y-%m-%d"
        ).date()

        remaining_days = (expiry - date.today()).days

        if remaining_days < 0:
            return "Expired"

        elif remaining_days <= 7:
            return "Expiring Soon"

        return "Fresh"

    except (ValueError, TypeError):

        return "Unknown"


# ==========================================
# FOOD WASTE SUGGESTIONS
# ==========================================

def get_food_waste_suggestion(item_name, category):

    item = item_name.strip().lower()
    category = category.strip().lower()

    suggestions = {

        "apple": "Prepare apple juice or fruit salad.",
        "banana": "Prepare a banana smoothie or pancakes.",
        "orange": "Prepare fresh orange juice.",
        "grape": "Prepare grape juice or fruit salad.",
        "guava": "Prepare guava juice or smoothie.",
        "jujube": "Prepare jujube juice.",
        "pomegranate": "Prepare fresh pomegranate juice.",
        "strawberry": "Prepare a strawberry smoothie.",

        "carrot": "Prepare carrot soup or salad.",
        "tomato": "Prepare tomato soup or sauce.",
        "potato": "Prepare mashed potatoes or potato curry.",
        "onion": "Use it in vegetable curry or soup.",
        "spinach": "Prepare spinach soup or curry.",
        "cabbage": "Prepare cabbage salad or stir-fry.",
        "broccoli": "Prepare broccoli soup or stir-fry.",
        "cucumber": "Prepare fresh cucumber salad.",

        "milk": "Check freshness and storage instructions.",
        "curd": "Use in curd rice if it is still fresh.",
        "yogurt": "Use in a smoothie if it is still fresh.",
        "cheese": "Use in sandwiches or pasta if properly stored.",
        "butter": "Use in cooking or baking if still fresh.",
        "paneer": "Prepare paneer curry if it is still fresh.",

        "bread": "Prepare bread toast or sandwiches.",
        "bun": "Prepare a vegetable bun sandwich.",
        "cake": "Use in a dessert if it is still fresh.",
        "cookies": "Enjoy with milk if still fresh.",
        "muffins": "Use as a snack if properly stored.",
        "croissant": "Prepare a croissant sandwich."
    }

    if item in suggestions:
        return suggestions[item]

    category_suggestions = {
        "fruits": "Prepare fruit juice or fruit salad.",
        "vegetables": "Prepare vegetable soup or healthy salad.",
        "dairy": "Check freshness and storage instructions.",
        "bakery": "Prepare toast or a suitable bakery snack.",
        "other": "Check the item's condition and storage instructions."
    }

    return category_suggestions.get(
        category,
        "Check the item's condition before deciding how to use it."
    )


# ==========================================
# IMAGE VALIDATION
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# CART COUNT AVAILABLE IN ALL TEMPLATES
# ==========================================

@app.context_processor
def inject_cart_count():

    cart_count = 0

    if "user_id" in session:

        conn = get_db_connection()

        try:

            result = conn.execute("""
                SELECT COALESCE(SUM(quantity), 0) AS total
                FROM cart_items
                WHERE user_id = ?
            """, (session["user_id"],)).fetchone()

            cart_count = result["total"]

        except sqlite3.Error as e:

            print("Cart Count Error:", e)

        finally:

            conn.close()

    return {"cart_count": cart_count}


# ==========================================
# HOME PAGE / SHOPPING PRODUCTS
# ==========================================

@app.route("/")
def home():

    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()

    conn = get_db_connection()

    try:

        query = """
            SELECT *
            FROM products
            WHERE stock > 0
        """

        parameters = []

        if search:

            query += """
                AND (
                    name LIKE ?
                    OR category LIKE ?
                    OR description LIKE ?
                )
            """

            search_value = f"%{search}%"

            parameters.extend([
                search_value,
                search_value,
                search_value
            ])

        if category and category.lower() != "all":

            query += " AND category = ?"
            parameters.append(category)

        query += " ORDER BY category, name"

        products = conn.execute(
            query,
            parameters
        ).fetchall()

    finally:

        conn.close()

    return render_template(
        "index.html",
        products=products,
        search=search,
        selected_category=category
    )


# ==========================================
# ADD PRODUCT TO CART
# ==========================================

@app.route("/api/cart/add", methods=["POST"])
def add_to_cart():

    if "user_id" not in session:

        return jsonify({
            "success": False,
            "message": "Please login to add products to your cart.",
            "login_required": True
        }), 401

    data = request.get_json(silent=True) or {}

    try:

        product_id = int(data.get("product_id"))
        quantity = int(data.get("quantity", 1))

        if product_id <= 0 or quantity <= 0:

            return jsonify({
                "success": False,
                "message": "Invalid product or quantity."
            }), 400

    except (TypeError, ValueError):

        return jsonify({
            "success": False,
            "message": "Invalid product details."
        }), 400

    conn = get_db_connection()

    try:

        conn.execute("BEGIN IMMEDIATE")

        product = conn.execute("""
            SELECT id, name, price, stock
            FROM products
            WHERE id = ?
        """, (product_id,)).fetchone()

        if product is None:

            conn.rollback()

            return jsonify({
                "success": False,
                "message": "Product not found."
            }), 404

        existing = conn.execute("""
            SELECT quantity
            FROM cart_items
            WHERE user_id = ? AND product_id = ?
        """, (
            session["user_id"],
            product_id
        )).fetchone()

        current_quantity = (
            existing["quantity"] if existing else 0
        )

        new_quantity = current_quantity + quantity

        if new_quantity > product["stock"]:

            conn.rollback()

            return jsonify({
                "success": False,
                "message": (
                    f"Only {product['stock']} units "
                    f"of {product['name']} are available."
                )
            }), 400

        conn.execute("""
            INSERT INTO cart_items
            (user_id, product_id, quantity)
            VALUES (?, ?, ?)

            ON CONFLICT(user_id, product_id)
            DO UPDATE SET quantity = excluded.quantity
        """, (
            session["user_id"],
            product_id,
            new_quantity
        ))

        conn.commit()

        cart_total = conn.execute("""
            SELECT COALESCE(SUM(quantity), 0) AS total
            FROM cart_items
            WHERE user_id = ?
        """, (session["user_id"],)).fetchone()["total"]

        return jsonify({
            "success": True,
            "message": f"{product['name']} added to your cart!",
            "cart_quantity": new_quantity,
            "cart_count": cart_total
        })

    except Exception as e:

        conn.rollback()
        print("Add to Cart Error:", e)

        return jsonify({
            "success": False,
            "message": "Unable to add product to cart."
        }), 500

    finally:

        conn.close()


# ==========================================
# VIEW SHOPPING CART
# ==========================================

@app.route("/cart")
@login_required
def cart():

    conn = get_db_connection()

    try:

        cart_items = conn.execute("""
            SELECT
                cart_items.id,
                cart_items.product_id,
                cart_items.quantity,
                products.name,
                products.category,
                products.price,
                products.image,
                products.stock,
                (cart_items.quantity * products.price) AS subtotal

            FROM cart_items

            JOIN products
                ON cart_items.product_id = products.id

            WHERE cart_items.user_id = ?

            ORDER BY cart_items.id DESC
        """, (session["user_id"],)).fetchall()

        total = sum(
            item["subtotal"] for item in cart_items
        )

    finally:

        conn.close()

    return render_template(
        "cart.html",
        cart_items=cart_items,
        total=total
    )


# ==========================================
# UPDATE CART QUANTITY
# ==========================================

@app.route("/cart/update/<int:item_id>", methods=["POST"])
@login_required
def update_cart(item_id):

    try:

        quantity = int(
            request.form.get("quantity", 1)
        )

        if quantity <= 0:
            raise ValueError

    except ValueError:

        flash("Please enter a valid quantity.")
        return redirect(url_for("cart"))

    conn = get_db_connection()

    try:

        item = conn.execute("""
            SELECT
                cart_items.id,
                products.stock,
                products.name

            FROM cart_items

            JOIN products
                ON cart_items.product_id = products.id

            WHERE cart_items.id = ?
            AND cart_items.user_id = ?
        """, (
            item_id,
            session["user_id"]
        )).fetchone()

        if item is None:

            flash("Cart item not found.")

        elif quantity > item["stock"]:

            flash(
                f"Only {item['stock']} units "
                f"of {item['name']} are available."
            )

        else:

            conn.execute("""
                UPDATE cart_items
                SET quantity = ?
                WHERE id = ?
                AND user_id = ?
            """, (
                quantity,
                item_id,
                session["user_id"]
            ))

            conn.commit()

            flash("Cart updated successfully!")

    except Exception as e:

        conn.rollback()
        print("Update Cart Error:", e)
        flash("Unable to update cart.")

    finally:

        conn.close()

    return redirect(url_for("cart"))


# ==========================================
# REMOVE ITEM FROM CART
# ==========================================

@app.route("/cart/remove/<int:item_id>", methods=["POST"])
@login_required
def remove_cart_item(item_id):

    conn = get_db_connection()

    try:

        conn.execute("""
            DELETE FROM cart_items
            WHERE id = ?
            AND user_id = ?
        """, (
            item_id,
            session["user_id"]
        ))

        conn.commit()

        flash("Product removed from cart.")

    except Exception as e:

        conn.rollback()
        print("Remove Cart Error:", e)
        flash("Unable to remove product.")

    finally:

        conn.close()

    return redirect(url_for("cart"))


# ==========================================
# REGISTRATION
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not all([
            name, email, phone, password, confirm_password
        ]):

            flash("Please fill in all fields.")
            return redirect(url_for("register"))

        if not re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+", email
        ):

            flash("Please enter a valid email address.")
            return redirect(url_for("register"))

        if not re.fullmatch(r"[0-9]{10}", phone):

            flash("Phone number must contain exactly 10 digits.")
            return redirect(url_for("register"))

        if len(password) < 8:

            flash("Password must contain at least 8 characters.")
            return redirect(url_for("register"))

        if password != confirm_password:

            flash("Passwords do not match.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        conn = get_db_connection()

        try:

            cursor = conn.execute("""
                INSERT INTO users
                (name, email, phone, password)
                VALUES (?, ?, ?, ?)
            """, (
                name,
                email,
                phone,
                hashed_password
            ))

            new_user_id = cursor.lastrowid

            user_count = conn.execute(
                "SELECT COUNT(*) AS user_count FROM users"
            ).fetchone()["user_count"]

            if user_count == 1:

                conn.execute("""
                    UPDATE groceries
                    SET user_id = ?
                    WHERE user_id IS NULL
                """, (new_user_id,))

            conn.commit()

            flash("Registration successful! Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            conn.rollback()
            flash("This email address is already registered.")

        except Exception as e:

            conn.rollback()
            print("Registration Error:", e)
            flash("Registration failed. Please try again.")

        finally:

            conn.close()

    return render_template("register.html")


# ==========================================
# LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:

            flash("Please enter email and password.")
            return redirect(url_for("login"))

        conn = get_db_connection()

        try:

            user = conn.execute("""
                SELECT *
                FROM users
                WHERE email = ?
            """, (email,)).fetchone()

        finally:

            conn.close()

        if user and check_password_hash(
            user["password"], password
        ):

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            flash("Login successful! Welcome to EcoBasket AI.")

            return redirect(url_for("home"))

        flash("Invalid email or password.")
        return redirect(url_for("login"))

    return render_template("login.html")


# ==========================================
# LOGOUT
# ==========================================

@app.route("/logout")
@login_required
def logout():

    session.clear()

    flash("You have logged out successfully.")

    return redirect(url_for("home"))


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    conn = get_db_connection()

    try:

        groceries = conn.execute("""
            SELECT
                id,
                COALESCE(NULLIF(item_name, ''), name) AS item_name,
                category,
                quantity,
                unit,
                purchase_date,
                expiry_date,
                created_at,
                user_id

            FROM groceries

            WHERE user_id = ?

            ORDER BY id DESC
        """, (session["user_id"],)).fetchall()

    finally:

        conn.close()

    fresh_count = 0
    expiring_count = 0
    expired_count = 0

    for item in groceries:

        status = get_expiry_status(item["expiry_date"])

        if status == "Fresh":
            fresh_count += 1

        elif status == "Expiring Soon":
            expiring_count += 1

        elif status == "Expired":
            expired_count += 1

    return render_template(
        "dashboard.html",
        groceries=groceries,
        fresh_count=fresh_count,
        expiring_count=expiring_count,
        expired_count=expired_count,
        get_expiry_status=get_expiry_status,
        get_food_waste_suggestion=get_food_waste_suggestion
    )


# ==========================================
# ADD GROCERY
# ==========================================

@app.route("/add_grocery", methods=["POST"])
@login_required
def add_grocery():

    item_name = request.form.get(
        "item_name", ""
    ).strip()

    category = request.form.get(
        "category", ""
    ).strip()

    quantity = request.form.get(
        "quantity", ""
    ).strip()

    expiry_date = request.form.get(
        "expiry_date", ""
    ).strip()

    unit = request.form.get(
        "unit", "items"
    ).strip() or "items"

    if not all([
        item_name,
        category,
        quantity,
        expiry_date
    ]):

        flash("Please fill in all grocery details.")
        return redirect(url_for("dashboard"))

    try:

        quantity = int(quantity)

        if quantity <= 0:
            raise ValueError

        datetime.strptime(expiry_date, "%Y-%m-%d")

    except ValueError:

        flash("Please enter a valid quantity and expiry date.")
        return redirect(url_for("dashboard"))

    conn = get_db_connection()

    try:

        columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(groceries)"
            ).fetchall()
        }

        values = {
            "name": item_name,
            "item_name": item_name,
            "category": category,
            "quantity": quantity,
            "unit": unit,
            "purchase_date": date.today().isoformat(),
            "expiry_date": expiry_date,
            "created_at": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "user_id": session["user_id"]
        }

        selected_columns = [
            column for column in values
            if column in columns
        ]

        query = f"""
            INSERT INTO groceries
            ({", ".join(selected_columns)})
            VALUES (
                {", ".join("?" for _ in selected_columns)}
            )
        """

        conn.execute(
            query,
            tuple(values[column] for column in selected_columns)
        )

        conn.commit()

        flash("Grocery added successfully!")

    except Exception as e:

        conn.rollback()
        print("Add Grocery Error:", e)
        flash("Unable to add grocery. Please try again.")

    finally:

        conn.close()

    return redirect(url_for("dashboard"))


# ==========================================
# EDIT GROCERY
# ==========================================

@app.route("/edit_grocery/<int:id>", methods=["GET", "POST"])
@login_required
def edit_grocery(id):

    conn = get_db_connection()

    grocery = conn.execute("""
        SELECT
            id,
            COALESCE(NULLIF(item_name, ''), name) AS item_name,
            category,
            quantity,
            unit,
            expiry_date

        FROM groceries

        WHERE id = ?
        AND user_id = ?
    """, (
        id,
        session["user_id"]
    )).fetchone()

    if grocery is None:

        conn.close()
        flash("Grocery item not found.")

        return redirect(url_for("dashboard"))

    if request.method == "POST":

        item_name = request.form.get(
            "item_name", ""
        ).strip()

        category = request.form.get(
            "category", ""
        ).strip()

        quantity = request.form.get(
            "quantity", ""
        ).strip()

        expiry_date = request.form.get(
            "expiry_date", ""
        ).strip()

        unit = request.form.get(
            "unit",
            grocery["unit"] or "items"
        ).strip() or "items"

        if not all([
            item_name,
            category,
            quantity,
            expiry_date
        ]):

            conn.close()
            flash("Please fill in all grocery details.")

            return redirect(url_for("edit_grocery", id=id))

        try:

            quantity = int(quantity)

            if quantity <= 0:
                raise ValueError

            datetime.strptime(expiry_date, "%Y-%m-%d")

        except ValueError:

            conn.close()
            flash("Please enter valid grocery details.")

            return redirect(url_for("edit_grocery", id=id))

        try:

            columns = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(groceries)"
                ).fetchall()
            }

            values = {
                "name": item_name,
                "item_name": item_name,
                "category": category,
                "quantity": quantity,
                "unit": unit,
                "expiry_date": expiry_date
            }

            selected_columns = [
                column for column in values
                if column in columns
            ]

            assignments = ", ".join(
                f"{column} = ?"
                for column in selected_columns
            )

            conn.execute(
                f"""
                UPDATE groceries
                SET {assignments}
                WHERE id = ?
                AND user_id = ?
                """,
                tuple(
                    values[column]
                    for column in selected_columns
                ) + (
                    id,
                    session["user_id"]
                )
            )

            conn.commit()

            flash("Grocery updated successfully!")

            return redirect(url_for("dashboard"))

        except Exception as e:

            conn.rollback()
            print("Edit Grocery Error:", e)
            flash("Unable to update grocery.")

        finally:

            conn.close()

        return redirect(url_for("edit_grocery", id=id))

    conn.close()

    return render_template(
        "edit_grocery.html",
        grocery=grocery
    )


# ==========================================
# DELETE GROCERY
# ==========================================

@app.route("/delete_grocery/<int:id>", methods=["POST"])
@login_required
def delete_grocery(id):

    conn = get_db_connection()

    try:

        conn.execute("""
            DELETE FROM groceries
            WHERE id = ?
            AND user_id = ?
        """, (
            id,
            session["user_id"]
        ))

        conn.commit()

        flash("Grocery deleted successfully!")

    except Exception as e:

        conn.rollback()
        print("Delete Grocery Error:", e)
        flash("Unable to delete grocery.")

    finally:

        conn.close()

    return redirect(url_for("dashboard"))


# ==========================================
# CHECKOUT
# ==========================================

@app.route("/checkout", methods=["GET", "POST"])
@login_required
def checkout():

    conn = get_db_connection()

    try:

        if request.method == "GET":

            cart_items = conn.execute("""
                SELECT
                    cart_items.id,
                    cart_items.product_id,
                    cart_items.quantity,
                    products.name,
                    products.price,
                    products.stock,
                    products.image,
                    (cart_items.quantity * products.price) AS subtotal

                FROM cart_items

                JOIN products
                    ON cart_items.product_id = products.id

                WHERE cart_items.user_id = ?
            """, (session["user_id"],)).fetchall()

            if not cart_items:

                flash("Your cart is empty.")
                return redirect(url_for("cart"))

            total = sum(
                item["subtotal"] for item in cart_items
            )

            user = conn.execute("""
                SELECT name, phone
                FROM users
                WHERE id = ?
            """, (session["user_id"],)).fetchone()

            return render_template(
                "checkout.html",
                cart_items=cart_items,
                total=total,
                customer_name=user["name"],
                phone=user["phone"]
            )

        customer_name = request.form.get(
            "customer_name", ""
        ).strip()

        phone = request.form.get(
            "phone", ""
        ).strip()

        address = request.form.get(
            "address", ""
        ).strip()

        payment_method = request.form.get(
            "payment_method", ""
        ).strip()

        if not customer_name or not address or not phone:

            flash("Please fill in all delivery details.")
            return redirect(url_for("checkout"))

        if not re.fullmatch(r"[0-9]{10}", phone):

            flash("Enter a valid 10-digit phone number.")
            return redirect(url_for("checkout"))

        if payment_method not in ["Cash on Delivery", "UPI"]:

            flash("Please select a valid payment method.")
            return redirect(url_for("checkout"))

        conn.execute("BEGIN IMMEDIATE")

        cart_items = conn.execute("""
            SELECT
                cart_items.product_id,
                cart_items.quantity,
                products.name,
                products.price,
                products.stock

            FROM cart_items

            JOIN products
                ON cart_items.product_id = products.id

            WHERE cart_items.user_id = ?
        """, (session["user_id"],)).fetchall()

        if not cart_items:

            conn.rollback()
            flash("Your cart is empty.")

            return redirect(url_for("cart"))

        total = sum(
            item["quantity"] * item["price"]
            for item in cart_items
        )

        for item in cart_items:

            if item["quantity"] > item["stock"]:

                conn.rollback()

                flash(
                    f"Insufficient stock for {item['name']}. "
                    "Please update your cart."
                )

                return redirect(url_for("cart"))

        cursor = conn.execute("""
            INSERT INTO orders (
                user_id,
                customer_name,
                phone,
                address,
                payment_method,
                payment_status,
                order_status,
                total_amount
            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session["user_id"],
            customer_name,
            phone,
            address,
            payment_method,
            "Pending",
            "Placed",
            total
        ))

        order_id = cursor.lastrowid

        for item in cart_items:

            conn.execute("""
                INSERT INTO order_items (
                    order_id,
                    product_id,
                    product_name,
                    quantity,
                    price
                )

                VALUES (?, ?, ?, ?, ?)
            """, (
                order_id,
                item["product_id"],
                item["name"],
                item["quantity"],
                item["price"]
            ))

            conn.execute("""
                UPDATE products
                SET stock = stock - ?
                WHERE id = ?
            """, (
                item["quantity"],
                item["product_id"]
            ))

        conn.execute("""
            DELETE FROM cart_items
            WHERE user_id = ?
        """, (session["user_id"],))

        conn.commit()

        flash(f"Order #{order_id} placed successfully!")

        return redirect(
            url_for("order_success", order_id=order_id)
        )

    except Exception as e:

        conn.rollback()

        print("Checkout Error:", e)

        flash("Unable to place your order. Please try again.")

        return redirect(url_for("cart"))

    finally:

        conn.close()


# ==========================================
# ORDER SUCCESS
# ==========================================

@app.route("/order-success/<int:order_id>")
@login_required
def order_success(order_id):

    conn = get_db_connection()

    try:

        order = conn.execute("""
            SELECT *
            FROM orders
            WHERE id = ?
            AND user_id = ?
        """, (
            order_id,
            session["user_id"]
        )).fetchone()

        if order is None:

            flash("Order not found.")
            return redirect(url_for("home"))

        order_items = conn.execute("""
            SELECT *
            FROM order_items
            WHERE order_id = ?
        """, (order_id,)).fetchall()

    finally:

        conn.close()

    return render_template(
        "order_success.html",
        order=order,
        order_items=order_items
    )


# ==========================================
# AI FRUIT FRESHNESS PREDICTION
# ==========================================

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():

    if request.method == "POST":

        if model is None:

            flash("AI model is not available.")
            return redirect(url_for("predict"))

        if "fruit_image" not in request.files:

            flash("Please select a fruit image.")
            return redirect(url_for("predict"))

        file = request.files["fruit_image"]

        if file.filename == "":

            flash("No image selected.")
            return redirect(url_for("predict"))

        if not allowed_file(file.filename):

            flash("Please upload a JPG, JPEG or PNG image.")
            return redirect(url_for("predict"))

        try:

            filename = secure_filename(file.filename)

            timestamp = datetime.now().strftime(
                "%Y%m%d%H%M%S%f"
            )

            image_filename = timestamp + "_" + filename

            image_path = os.path.join(
                UPLOAD_FOLDER,
                image_filename
            )

            # Save uploaded image
            file.save(image_path)

            # Open and preprocess image
            with Image.open(image_path) as uploaded_image:

                image = uploaded_image.convert("RGB")

                image = image.resize(
                    (IMG_SIZE, IMG_SIZE)
                )

                image_array = np.array(image) / 255.0

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Make AI prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = int(
                np.argmax(predictions[0])
            )

            predicted_category = categories[predicted_index]

            confidence = float(
                predictions[0][predicted_index] * 100
            )

            # Identify fruit and freshness
            if predicted_category.startswith("Fresh"):

                freshness = "FRESH"

                fruit_name = predicted_category.replace(
                    "Fresh", ""
                )

            else:

                freshness = "ROTTEN"

                fruit_name = predicted_category.replace(
                    "Rotten", ""
                )

            # Get storage recommendation
            storage_recommendation = get_fruit_recommendation(
                fruit_name,
                freshness
            )

            # Generate freshness advice
            if freshness == "FRESH":

                freshness_advice = (
                    f"Your {fruit_name} was classified as fresh. "
                    "Store it properly to maintain its quality."
                )

            else:

                freshness_advice = (
                    f"Your {fruit_name} was classified as rotten. "
                    "Avoid consuming fruit that shows signs of spoilage."
                )

            # Display prediction result
            return render_template(
                "predict.html",

                prediction=predicted_category,

                fruit_name=fruit_name,

                freshness=freshness,

                confidence=round(confidence, 2),

                image_filename=image_filename,

                storage_recommendation=storage_recommendation,

                freshness_advice=freshness_advice
            )

        except Exception as e:

            print("Prediction Error:", e)

            flash(
                "Unable to process the image. Please try another image."
            )

            return redirect(url_for("predict"))

    return render_template("predict.html")


# ==========================================
# DISPLAY UPLOADED IMAGE
# ==========================================

@app.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    flash("Image size must be less than 10 MB.")

    return redirect(url_for("predict"))


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    initialize_database()

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )