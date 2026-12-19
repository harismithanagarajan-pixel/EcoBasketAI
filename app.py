from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_from_directory, session, jsonify
)

import os
import re
import json
import sqlite3
import requests
import numpy as np
import tensorflow as tf

from datetime import datetime, date
from functools import wraps
from PIL import Image

from dotenv import load_dotenv
from google import genai

from werkzeug.utils import secure_filename
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()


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


def allowed_file(filename):
    """Return True only for supported image file extensions."""
    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# GEMINI AI CONFIGURATION
# ==========================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = None

if GEMINI_API_KEY:

    try:

        gemini_client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        print("Gemini AI Connected Successfully!")

    except Exception as e:

        print("Gemini AI Initialization Error:", e)

else:

    print("WARNING: GEMINI_API_KEY not found in .env file.")


# ==========================================
# RECIPE API CONFIGURATION
# ==========================================

MEALDB_URL = "https://www.themealdb.com/api/json/v1/1"


# ==========================================
# AI MODEL CATEGORIES
# ==========================================

categories = [
    "FreshApple", "FreshBanana", "FreshGrape",
    "FreshGuava", "FreshJujube", "FreshOrange",
    "FreshPomegranate", "FreshStrawberry",
    "RottenApple", "RottenBanana", "RottenGrape",
    "RottenGuava", "RottenJujube", "RottenOrange",
    "RottenPomegranate", "RottenStrawberry"
]


# ==========================================
# FRUIT RECOMMENDATIONS
# ==========================================

fruit_recommendations = {
    "apple": {
        "fresh": "Store apples in the refrigerator.",
        "rotten": "Do not consume fruit showing signs of spoilage."
    },
    "banana": {
        "fresh": "Keep bananas at room temperature until ripe.",
        "rotten": "Discard bananas showing mould or spoilage."
    },
    "grape": {
        "fresh": "Store grapes in the refrigerator.",
        "rotten": "Discard grapes showing mould."
    },
    "guava": {
        "fresh": "Refrigerate ripe guavas.",
        "rotten": "Avoid consuming spoiled guavas."
    },
    "jujube": {
        "fresh": "Store fresh jujubes in a cool place.",
        "rotten": "Discard jujubes showing mould."
    },
    "orange": {
        "fresh": "Store oranges in a cool place.",
        "rotten": "Discard oranges showing mould."
    },
    "pomegranate": {
        "fresh": "Store whole pomegranates in a cool place.",
        "rotten": "Avoid consuming spoiled pomegranates."
    },
    "strawberry": {
        "fresh": "Refrigerate strawberries.",
        "rotten": "Discard strawberries showing mould."
    }
}


def get_fruit_recommendation(fruit_name, freshness):

    fruit = fruit_name.strip().lower()

    recommendation = fruit_recommendations.get(
        fruit,
        {
            "fresh": "Store the fruit in a cool place.",
            "rotten": "Avoid consuming spoiled fruit."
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
            raise ValueError("Model output does not match categories.")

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
# INITIAL PRODUCTS
# ==========================================

def insert_initial_products(conn):

    count = conn.execute(
        "SELECT COUNT(*) AS total FROM products"
    ).fetchone()["total"]

    if count > 0:
        return

    products = [
        ("Apple", "Fruits", 120, "Fresh red apples", "🍎", 100),
        ("Banana", "Fruits", 50, "Fresh bananas", "🍌", 100),
        ("Orange", "Fruits", 80, "Fresh oranges", "🍊", 100),
        ("Grapes", "Fruits", 90, "Sweet grapes", "🍇", 100),

        ("Tomato", "Vegetables", 35, "Fresh tomatoes", "🍅", 100),
        ("Carrot", "Vegetables", 45, "Fresh carrots", "🥕", 100),
        ("Potato", "Vegetables", 30, "Fresh potatoes", "🥔", 100),
        ("Onion", "Vegetables", 40, "Fresh onions", "🧅", 100),

        ("Milk", "Dairy", 30, "Fresh milk", "🥛", 100),
        ("Cheese", "Dairy", 120, "Creamy cheese", "🧀", 50),
        ("Butter", "Dairy", 55, "Fresh butter", "🧈", 50),
        ("Curd", "Dairy", 35, "Fresh curd", "🥣", 100),

        ("Bread", "Bakery", 40, "Fresh bread", "🍞", 50),
        ("Cake", "Bakery", 150, "Fresh cake", "🍰", 30),
        ("Cookies", "Bakery", 60, "Crunchy cookies", "🍪", 50),

        ("Chips", "Snacks", 20, "Potato chips", "🍟", 100),
        ("Popcorn", "Snacks", 40, "Popcorn", "🍿", 50),
        ("Chocolate", "Snacks", 50, "Chocolate", "🍫", 100),

        ("Orange Juice", "Beverages", 60, "Orange juice", "🧃", 50),
        ("Water Bottle", "Beverages", 20, "Drinking water", "💧", 100)
    ]

    conn.executemany("""
        INSERT INTO products
        (name, category, price, description, image, stock)
        VALUES (?, ?, ?, ?, ?, ?)
    """, products)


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
                user_id INTEGER REFERENCES users(id),
                price REAL NOT NULL DEFAULT 0,
                product_id INTEGER
            )
        """)

        grocery_columns = {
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
            "user_id": "INTEGER REFERENCES users(id)",
            "price": "REAL NOT NULL DEFAULT 0",
            "product_id": "INTEGER"
        }

        for column, definition in required_columns.items():

            if column not in grocery_columns:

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

        product_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(products)"
            ).fetchall()
        }

        product_required_columns = {
            "description": "TEXT",
            "image": "TEXT",
            "stock": "INTEGER DEFAULT 100",
            "created_at": "TIMESTAMP"
        }

        for column, definition in product_required_columns.items():

            if column not in product_columns:

                conn.execute(
                    f"ALTER TABLE products ADD COLUMN "
                    f"{column} {definition}"
                )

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

        if remaining_days <= 7:
            return "Expiring Soon"

        return "Fresh"

    except (ValueError, TypeError):
        return "Unknown"


def get_food_waste_suggestion(item):
    """Give a simple suggestion based on an inventory item's expiry status."""
    status = get_expiry_status(item["expiry_date"])
    name = item["item_name"] or "this item"

    if status == "Expired":
        return f"{name} is expired. Please check its condition and discard it if unsafe."
    if status == "Expiring Soon":
        return f"Use {name} soon. Plan a meal with it to reduce food waste."
    if status == "Fresh":
        return f"{name} is still fresh. Store it properly to keep it fresh longer."
    return f"Check the expiry date for {name}."

# ==========================================
# CART COUNT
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
# HOME / SHOPPING CATALOGUE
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

            value = f"%{search}%"

            parameters.extend([value, value, value])

        if category and category.lower() != "all":

            query += " AND category = ?"
            parameters.append(category)

        query += " ORDER BY category, name"

        products = conn.execute(
            query, parameters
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
# AI SHOPPING ASSISTANT PAGE
# ==========================================

@app.route("/ai-assistant")
def ai_assistant():

    return render_template("ai_assistant.html")


# ==========================================
# AI SHOPPING ASSISTANT CHAT API
# GEMINI POWERED PRODUCT RECOMMENDATIONS
# ==========================================

@app.route("/ai-assistant/chat", methods=["POST"])
def ai_shopping_assistant():

    data = request.get_json(silent=True) or {}

    message = str(data.get("message", "")).strip()

    if not message:

        return jsonify({
            "reply": "Please enter something to search!",
            "products": []
        })

    conn = get_db_connection()

    try:

        # Get actual available products from database

        available_products = conn.execute("""
            SELECT id, name, category, price, description, stock
            FROM products
            WHERE stock > 0
            ORDER BY category, name
            LIMIT 100
        """).fetchall()

        if not available_products:

            return jsonify({
                "reply": "Sorry! No products are currently available.",
                "products": []
            })

        product_catalogue = []

        for p in available_products:

            product_catalogue.append({
                "id": p["id"],
                "name": p["name"],
                "category": p["category"],
                "price": float(p["price"]),
                "description": p["description"],
                "stock": p["stock"]
            })

        recommended_ids = []
        reply = ""

        # ======================================
        # GEMINI AI RECOMMENDATION
        # ======================================

        if gemini_client:

            try:

                prompt = f"""
You are EcoBasket AI, a friendly and intelligent
grocery shopping assistant.

CUSTOMER MESSAGE:
{message}

AVAILABLE PRODUCTS:
{json.dumps(product_catalogue)}

YOUR TASK:

1. Understand what the customer wants.
2. Recommend suitable products only from the
   available product catalogue.
3. Consider the customer's budget if mentioned.
4. Consider healthy food preferences if mentioned.
5. Recommend products from the requested category.
6. Never invent products or prices.
7. Never recommend products with zero stock.
8. Give a short, friendly and useful explanation.
9. Recommend a maximum of 8 products.

IMPORTANT:
Only return product IDs that exist in the catalogue.
If no products match, return an empty ID list.

RETURN ONLY VALID JSON IN THIS FORMAT:

{{
    "reply": "Your helpful response to the customer",
    "recommended_product_ids": [1, 2, 3]
}}
"""

                response = gemini_client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

                ai_text = response.text.strip()

                # Remove markdown formatting if returned by Gemini

                ai_text = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    ai_text
                ).strip()

                ai_result = json.loads(ai_text)

                reply = str(
                    ai_result.get(
                        "reply",
                        "Here are some products for you!"
                    )
                )

                recommended_ids = ai_result.get(
                    "recommended_product_ids",
                    []
                )

                if not isinstance(recommended_ids, list):
                    recommended_ids = []

            except Exception as e:

                print("Gemini Shopping Assistant Error:", e)

                reply = ""
                recommended_ids = []

        # ======================================
        # VALIDATE AI RECOMMENDATIONS
        # ======================================

        valid_ids = []

        for product_id in recommended_ids:

            try:

                product_id = int(product_id)

                if product_id not in valid_ids:
                    valid_ids.append(product_id)

            except (TypeError, ValueError):

                continue

        # Only accept IDs from actual available products

        available_ids = {
            p["id"] for p in available_products
        }

        valid_ids = [
            product_id
            for product_id in valid_ids
            if product_id in available_ids
        ]

        # ======================================
        # BUDGET VALIDATION
        # ======================================

        budget_match = re.search(
            r"(?:under|below|within|budget(?:\s+of)?|for)\s*₹?\s*(\d{2,})|₹\s*(\d{2,})",
            message.lower()
        )

        budget = None

        if budget_match:

            budget = int(
                budget_match.group(1)
                or budget_match.group(2)
            )

        if budget is not None:

            valid_ids = [
                p["id"]
                for p in available_products
                if p["id"] in valid_ids
                and float(p["price"]) <= budget
            ]

        # ======================================
        # FETCH RECOMMENDED PRODUCTS
        # ======================================

        products = []

        if valid_ids:

            placeholders = ",".join(
                ["?"] * len(valid_ids)
            )

            products = conn.execute(f"""
                SELECT id, name, price, stock
                FROM products
                WHERE id IN ({placeholders})
                AND stock > 0
                ORDER BY category, name
            """, valid_ids).fetchall()

        # ======================================
        # FALLBACK IF GEMINI IS UNAVAILABLE
        # ======================================

        if not products:

            lower_message = message.lower()

            category = None

            if "fruit" in lower_message:
                category = "Fruits"

            elif "vegetable" in lower_message:
                category = "Vegetables"

            elif "dairy" in lower_message or "milk" in lower_message:
                category = "Dairy"

            elif "bakery" in lower_message or "bread" in lower_message:
                category = "Bakery"

            elif "snack" in lower_message:
                category = "Snacks"

            elif "beverage" in lower_message or "drink" in lower_message:
                category = "Beverages"

            if "healthy" in lower_message:

                products = conn.execute("""
                    SELECT id, name, price, stock
                    FROM products
                    WHERE category IN ('Fruits', 'Vegetables')
                    AND stock > 0
                    ORDER BY price ASC
                    LIMIT 8
                """).fetchall()

                reply = (
                    "Here are some healthy grocery suggestions! 🥗"
                )

            elif budget is not None:

                products = conn.execute("""
                    SELECT id, name, price, stock
                    FROM products
                    WHERE stock > 0
                    AND price <= ?
                    ORDER BY price ASC
                    LIMIT 8
                """, (budget,)).fetchall()

                reply = (
                    f"Here are available products within "
                    f"your ₹{budget} budget! 💰"
                )

            elif category:

                products = conn.execute("""
                    SELECT id, name, price, stock
                    FROM products
                    WHERE category = ?
                    AND stock > 0
                    ORDER BY name
                    LIMIT 8
                """, (category,)).fetchall()

                reply = (
                    f"Here are the available "
                    f"{category.lower()}! 😊"
                )

            else:

                search_words = lower_message.replace(
                    "?", ""
                ).split()

                ignored_words = {
                    "show", "find", "give", "me", "some",
                    "please", "what", "have", "available",
                    "search", "want", "need", "the", "for",
                    "list", "products", "product", "get",
                    "can", "you", "i", "am", "looking"
                }

                for word in search_words:

                    if len(word) < 3 or word in ignored_words:
                        continue

                    products = conn.execute("""
                        SELECT id, name, price, stock
                        FROM products
                        WHERE stock > 0
                        AND (
                            name LIKE ?
                            OR description LIKE ?
                            OR category LIKE ?
                        )
                        LIMIT 8
                    """, (
                        "%" + word + "%",
                        "%" + word + "%",
                        "%" + word + "%"
                    )).fetchall()

                    if products:
                        break

                if products:

                    reply = "I found these products for you! 🛒"

                else:

                    reply = (
                        "Sorry! I couldn't find matching products. "
                        "Try searching for fruits, vegetables, "
                        "milk, bread or snacks."
                    )

        # ======================================
        # FINAL RESPONSE
        # ======================================

        return jsonify({

            "reply": reply,

            "products": [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "price": p["price"],
                    "stock": p["stock"]
                }

                for p in products
            ]

        })

    except Exception as e:

        print("AI Shopping Assistant Error:", e)

        return jsonify({
            "reply": "Something went wrong. Please try again.",
            "products": []
        }), 500

    finally:

        conn.close()


# ==========================================
# ADD PRODUCT TO CART
# ==========================================
@app.route("/cart/add/<int:product_id>", methods=["POST"])
@app.route("/add_to_cart/<int:product_id>", methods=["POST"])
@login_required
def add_to_cart(product_id):

    try:
        quantity = int(request.form.get("quantity", 1))
        if quantity < 1:
            raise ValueError
    except (TypeError, ValueError):
        flash("Please enter a valid quantity.")
        return redirect(url_for("home"))

    conn = get_db_connection()
    try:
        product = conn.execute(
            "SELECT id, name, stock FROM products WHERE id = ?",
            (product_id,)
        ).fetchone()

        if product is None:
            flash("Product not found.")
            return redirect(url_for("home"))

        if product["stock"] < quantity:
            flash(f"Only {product['stock']} units of {product['name']} are available.")
            return redirect(url_for("home"))

        existing = conn.execute(
            "SELECT quantity FROM cart_items WHERE user_id = ? AND product_id = ?",
            (session["user_id"], product_id)
        ).fetchone()

        new_quantity = quantity + (existing["quantity"] if existing else 0)
        if new_quantity > product["stock"]:
            flash(f"Only {product['stock']} units of {product['name']} are available.")
            return redirect(url_for("home"))

        conn.execute("""
            INSERT INTO cart_items (user_id, product_id, quantity)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id, product_id)
            DO UPDATE SET quantity = excluded.quantity
        """, (session["user_id"], product_id, new_quantity))
        conn.commit()
        flash(f"{product['name']} added to your cart!")

    except Exception as e:
        conn.rollback()
        print("Add To Cart Error:", e)
        flash("Unable to add this product to your cart.")
    finally:
        conn.close()

    return redirect(url_for("cart"))


# ==========================================
# VIEW CART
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

        total = sum(item["subtotal"] for item in cart_items)

    finally:

        conn.close()

    return render_template(
        "cart.html",
        cart_items=cart_items,
        total=total
    )


# ==========================================
# UPDATE CART
# ==========================================

@app.route("/cart/update/<int:item_id>", methods=["POST"])
@login_required
def update_cart(item_id):

    try:

        quantity = int(request.form.get("quantity", 1))

        if quantity <= 0:
            raise ValueError

    except ValueError:

        flash("Please enter a valid quantity.")
        return redirect(url_for("cart"))

    conn = get_db_connection()

    try:

        item = conn.execute("""
            SELECT cart_items.id, products.stock, products.name
            FROM cart_items
            JOIN products ON cart_items.product_id = products.id
            WHERE cart_items.id = ?
            AND cart_items.user_id = ?
        """, (item_id, session["user_id"])).fetchone()

        if item is None:

            flash("Cart item not found.")

        elif quantity > item["stock"]:

            flash(f"Only {item['stock']} units of {item['name']} available.")

        else:

            conn.execute("""
                UPDATE cart_items
                SET quantity = ?
                WHERE id = ?
                AND user_id = ?
            """, (quantity, item_id, session["user_id"]))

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
# REMOVE CART ITEM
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
        """, (item_id, session["user_id"]))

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
        confirm_password = request.form.get("confirm_password", "")

        if not all([name, email, phone, password, confirm_password]):

            flash("Please fill in all fields.")
            return redirect(url_for("register"))

        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):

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
            """, (name, email, phone, hashed_password))

            new_user_id = cursor.lastrowid

            user_count = conn.execute(
                "SELECT COUNT(*) AS total FROM users"
            ).fetchone()["total"]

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
            flash("Registration failed.")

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

        if user and check_password_hash(user["password"], password):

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
                user_id,
                price,
                product_id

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
# ADD GROCERY TO INVENTORY AND CATALOGUE
# ==========================================

@app.route("/add_grocery", methods=["POST"])
@login_required
def add_grocery():

    item_name = request.form.get("item_name", "").strip()
    category = request.form.get("category", "").strip()
    quantity = request.form.get("quantity", "").strip()
    expiry_date = request.form.get("expiry_date", "").strip()
    unit = request.form.get("unit", "items").strip() or "items"
    price = request.form.get("price", "").strip()

    if not all([
        item_name, category, quantity, expiry_date, price
    ]):

        flash("Please fill in all grocery details.")
        return redirect(url_for("dashboard"))

    allowed_categories = [
        "Fruits", "Vegetables", "Dairy",
        "Bakery", "Snacks", "Beverages", "Other"
    ]

    if category not in allowed_categories:

        flash("Please select a valid category.")
        return redirect(url_for("dashboard"))

    try:

        quantity = int(quantity)
        price = float(price)

        if quantity <= 0 or price <= 0:
            raise ValueError

        datetime.strptime(expiry_date, "%Y-%m-%d")

    except ValueError:

        flash("Enter valid quantity, price and expiry date.")
        return redirect(url_for("dashboard"))

    image_icons = {
        "apple": "🍎",
        "banana": "🍌",
        "orange": "🍊",
        "grapes": "🍇",
        "tomato": "🍅",
        "carrot": "🥕",
        "potato": "🥔",
        "onion": "🧅",
        "milk": "🥛",
        "cheese": "🧀",
        "bread": "🍞",
        "cake": "🍰",
        "chocolate": "🍫"
    }

    image = image_icons.get(item_name.lower(), "🛒")

    conn = get_db_connection()

    try:

        conn.execute("BEGIN IMMEDIATE")

        cursor = conn.execute("""
            INSERT INTO products
            (name, category, price, description, image, stock)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            item_name,
            category,
            price,
            f"Fresh {item_name}",
            image,
            quantity
        ))

        product_id = cursor.lastrowid

        conn.execute("""
            INSERT INTO groceries (
                name,
                item_name,
                category,
                quantity,
                unit,
                purchase_date,
                expiry_date,
                user_id,
                price,
                product_id
            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            item_name,
            item_name,
            category,
            quantity,
            unit,
            date.today().isoformat(),
            expiry_date,
            session["user_id"],
            price,
            product_id
        ))

        conn.commit()

        flash(
            f"{item_name} added successfully! "
            f"Price: ₹{price:.2f}. Available in the shopping catalogue."
        )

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
            expiry_date,
            price,
            product_id
        FROM groceries
        WHERE id = ?
        AND user_id = ?
    """, (id, session["user_id"])).fetchone()

    if grocery is None:
        conn.close()
        flash("Grocery item not found.")
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        item_name = request.form.get("item_name", "").strip()
        category = request.form.get("category", "").strip()
        quantity = request.form.get("quantity", "").strip()
        expiry_date = request.form.get("expiry_date", "").strip()
        unit = request.form.get("unit", "items").strip()
        price = request.form.get("price", str(grocery["price"])).strip()

        try:
            quantity = int(quantity)
            price = float(price)

            if not item_name or not category:
                raise ValueError

            if quantity <= 0 or price <= 0:
                raise ValueError

            datetime.strptime(expiry_date, "%Y-%m-%d")

        except ValueError:
            conn.close()
            flash("Please enter valid grocery details.")
            return redirect(url_for("edit_grocery", id=id))

        try:
            conn.execute("""
                UPDATE groceries
                SET name = ?,
                    item_name = ?,
                    category = ?,
                    quantity = ?,
                    unit = ?,
                    expiry_date = ?,
                    price = ?
                WHERE id = ?
                AND user_id = ?
            """, (
                item_name,
                item_name,
                category,
                quantity,
                unit,
                expiry_date,
                price,
                id,
                session["user_id"]
            ))

            if grocery["product_id"]:
                conn.execute("""
                    UPDATE products
                    SET name = ?,
                        category = ?,
                        price = ?,
                        stock = ?
                    WHERE id = ?
                """, (
                    item_name,
                    category,
                    price,
                    quantity,
                    grocery["product_id"]
                ))

            conn.commit()
            flash("Grocery updated successfully!")

        except Exception as e:
            conn.rollback()
            print("Edit Grocery Error:", e)
            flash("Unable to update grocery.")

        finally:
            conn.close()

        return redirect(url_for("dashboard"))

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
        grocery = conn.execute("""
            SELECT product_id
            FROM groceries
            WHERE id = ?
            AND user_id = ?
        """, (id, session["user_id"])).fetchone()

        if grocery is None:
            flash("Grocery item not found.")
            return redirect(url_for("dashboard"))

        product_id = grocery["product_id"]

        conn.execute("""
            DELETE FROM groceries
            WHERE id = ?
            AND user_id = ?
        """, (id, session["user_id"]))

        if product_id:
            conn.execute("""
                DELETE FROM cart_items
                WHERE product_id = ?
            """, (product_id,))

            conn.execute("""
                DELETE FROM products
                WHERE id = ?
            """, (product_id,))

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

            total = sum(item["subtotal"] for item in cart_items)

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

        customer_name = request.form.get("customer_name", "").strip()
        phone = request.form.get("phone", "").strip()
        address = request.form.get("address", "").strip()
        payment_method = request.form.get("payment_method", "").strip()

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
                flash(f"Insufficient stock for {item['name']}.")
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
        """, (order_id, session["user_id"])).fetchone()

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
# AI FRUIT FRESHNESS DETECTION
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

        image_path = None

        try:
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
            image_filename = timestamp + "_" + filename

            image_path = os.path.join(
                UPLOAD_FOLDER,
                image_filename
            )

            file.save(image_path)

            with Image.open(image_path) as uploaded_image:
                image = uploaded_image.convert("RGB")
                image = image.resize((IMG_SIZE, IMG_SIZE))
                image_array = np.array(image) / 255.0

            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = int(np.argmax(predictions[0]))
            predicted_category = categories[predicted_index]

            confidence = float(
                predictions[0][predicted_index] * 100
            )

            if predicted_category.startswith("Fresh"):
                freshness = "FRESH"
                fruit_name = predicted_category.replace("Fresh", "")
            else:
                freshness = "ROTTEN"
                fruit_name = predicted_category.replace("Rotten", "")

            storage_recommendation = get_fruit_recommendation(
                fruit_name,
                freshness
            )

            return render_template(
                "predict.html",
                predicted_category=predicted_category,
                fruit_name=fruit_name,
                freshness=freshness,
                confidence=round(confidence, 2),
                storage_recommendation=storage_recommendation,
                image_filename=image_filename
            )

        except Exception as e:
            print("Fruit Prediction Error:", e)
            flash("Unable to analyse the image. Please try again.")
            return redirect(url_for("predict"))

    return render_template("predict.html")


# ==========================================
# ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    flash("Image size must be less than 10 MB.")
    return redirect(url_for("predict"))


# ==========================================
# FETCH COMPLETE RECIPE DETAILS
# ==========================================

def fetch_recipe_details(meal):

    ingredients = []

    for i in range(1, 21):

        ingredient = meal.get(f"strIngredient{i}", "")
        measure = meal.get(f"strMeasure{i}", "")

        if ingredient and ingredient.strip():

            ingredients.append({
                "name": ingredient.strip(),
                "measure": measure.strip() if measure else ""
            })

    instructions_text = meal.get("strInstructions", "")

    instructions = [
        step.strip()
        for step in instructions_text.replace("\r", "\n").split("\n")
        if step.strip()
    ]

    if len(instructions) <= 1 and instructions_text:

        instructions = [
            step.strip()
            for step in instructions_text.replace("!", ".").split(".")
            if step.strip()
        ]

    return {
        "id": meal.get("idMeal"),
        "name": meal.get("strMeal", "Unknown Recipe"),
        "image": meal.get("strMealThumb", ""),
        "category": meal.get("strCategory") or "Not available",
        "area": meal.get("strArea") or "Not available",
        "time": "Not available",
        "emoji": "🍽️",
        "ingredients": ingredients,
        "instructions": instructions,
        "youtube": meal.get("strYoutube", ""),
        "source": meal.get("strSource", ""),
        "ai_generated": False
    }


# ==========================================
# GENERATE RECIPE USING GEMINI AI
# ==========================================

def generate_ai_recipe(recipe_name):

    if gemini_client is None:

        raise RuntimeError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
        )

    prompt = f"""
You are an expert cooking assistant for EcoBasket AI.

Create a practical, accurate, beginner-friendly recipe for:
{recipe_name}

The recipe may be Indian or international, vegetarian or non-vegetarian.

Return ONLY valid JSON in this exact structure:

{{
    "name": "Recipe name",
    "category": "Vegetarian or Non-Vegetarian",
    "area": "Cuisine",
    "time": "Preparation and cooking time",
    "emoji": "Suitable food emoji",
    "ingredients": [
        {{
            "name": "Ingredient name",
            "measure": "Quantity"
        }}
    ],
    "instructions": [
        "Step 1",
        "Step 2",
        "Step 3"
    ]
}}

Requirements:

- Include at least 5 ingredients when appropriate.
- Include realistic quantities.
- Give clear cooking instructions.
- Make the instructions beginner-friendly.
- Do not include markdown or code fences.
- If the requested term is not a food or recipe, return:
  {{"error": "Please enter a valid food or recipe name."}}
"""

    response = gemini_client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    if not response.text:

        raise ValueError("Gemini returned an empty response.")

    recipe_data = json.loads(response.text)

    if recipe_data.get("error"):

        raise ValueError(recipe_data["error"])

    ingredients = recipe_data.get("ingredients", [])
    instructions = recipe_data.get("instructions", [])

    if not isinstance(ingredients, list) or not ingredients:

        raise ValueError("The AI recipe did not contain ingredients.")

    if not isinstance(instructions, list) or not instructions:

        raise ValueError("The AI recipe did not contain cooking steps.")

    return {
        "id": "AI_GENERATED",
        "name": recipe_data.get("name", recipe_name),
        "image": "",
        "category": recipe_data.get("category", "AI Generated"),
        "area": recipe_data.get("area", "Various"),
        "time": recipe_data.get("time", "Not available"),
        "emoji": recipe_data.get("emoji", "🍽️"),
        "ingredients": ingredients,
        "instructions": instructions,
        "youtube": "",
        "source": "",
        "ai_generated": True
    }


# ==========================================
# LIVE RECIPE SEARCH + GEMINI AI FALLBACK
# ==========================================

@app.route("/recipes")
@login_required
def recipe_suggestions():

    search = request.args.get("search", "").strip()

    recipes = []
    error_message = ""

    if search:

        # FIRST: SEARCH THEMEALDB BY RECIPE NAME.

        try:

            response = requests.get(
                f"{MEALDB_URL}/search.php",
                params={"s": search},
                timeout=12
            )

            response.raise_for_status()

            data = response.json()

            meals = data.get("meals") or []

            # SEARCH BY INGREDIENT IF IT IS A SINGLE WORD.

            if not meals and len(search.split()) == 1:

                response = requests.get(
                    f"{MEALDB_URL}/filter.php",
                    params={"i": search},
                    timeout=12
                )

                response.raise_for_status()

                ingredient_data = response.json()

                meal_list = ingredient_data.get("meals") or []

                for meal in meal_list[:10]:

                    detail_response = requests.get(
                        f"{MEALDB_URL}/lookup.php",
                        params={"i": meal["idMeal"]},
                        timeout=12
                    )

                    detail_response.raise_for_status()

                    detail_data = detail_response.json()

                    detailed_meals = detail_data.get("meals") or []

                    if detailed_meals:

                        meals.extend(detailed_meals)

            # REMOVE DUPLICATE RECIPES.

            unique_meals = {}

            for meal in meals:

                meal_id = meal.get("idMeal")

                if meal_id:

                    unique_meals[meal_id] = meal

            if unique_meals:

                recipes = [
                    fetch_recipe_details(meal)
                    for meal in unique_meals.values()
                ]

        except requests.exceptions.RequestException as e:

            print("TheMealDB Search Error:", e)

        except Exception as e:

            print("TheMealDB Processing Error:", e)

        # IF THEMEALDB DOES NOT FIND THE RECIPE,
        # GENERATE IT USING GEMINI AI.

        if not recipes:

            try:

                print("Recipe not found in TheMealDB.")
                print("Generating recipe using Gemini AI...")

                ai_recipe = generate_ai_recipe(search)

                recipes.append(ai_recipe)

                print("Gemini AI recipe generated successfully!")

            except Exception as e:

                print("Gemini AI Recipe Error:", e)

                if gemini_client is None:

                    error_message = (
                        "This recipe was not found in TheMealDB. "
                        "Gemini AI is not configured. "
                        "Please check your .env file."
                    )

                else:

                    error_message = (
                        "Unable to generate this recipe right now. "
                        "Please try again in a moment."
                    )

    else:

        # SHOW POPULAR RECIPES WHEN SEARCH IS EMPTY.

        popular_categories = [
            "Chicken",
            "Vegetarian",
            "Seafood",
            "Pasta",
            "Dessert"
        ]

        popular_meals = {}

        try:

            for category in popular_categories:

                response = requests.get(
                    f"{MEALDB_URL}/filter.php",
                    params={"c": category},
                    timeout=12
                )

                response.raise_for_status()

                category_data = response.json()

                category_meals = category_data.get("meals") or []

                for meal in category_meals[:3]:

                    popular_meals[meal["idMeal"]] = meal

            # FETCH COMPLETE RECIPE DETAILS.

            for meal in list(popular_meals.values()):

                detail_response = requests.get(
                    f"{MEALDB_URL}/lookup.php",
                    params={"i": meal["idMeal"]},
                    timeout=12
                )

                detail_response.raise_for_status()

                detail_data = detail_response.json()

                detailed_meals = detail_data.get("meals") or []

                if detailed_meals:

                    recipes.append(
                        fetch_recipe_details(detailed_meals[0])
                    )

        except requests.exceptions.RequestException as e:

            print("Popular Recipe API Error:", e)

            error_message = (
                "Unable to load popular recipes. "
                "Please check your internet connection."
            )

        except Exception as e:

            print("Popular Recipe Error:", e)

            error_message = (
                "Something went wrong while loading popular recipes."
            )

    return render_template(
        "recipes.html",
        recipes=recipes,
        search=search,
        error_message=error_message
    )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    initialize_database()
    _database_initialized = True

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )


