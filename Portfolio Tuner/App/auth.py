import pandas as pd
import streamlit_authenticator as stauth
import bcrypt
import os
import streamlit as st

# File to store users
USERS_FILE = "Portfolio Tuner/App/users.csv"

def load_users():
    if os.path.exists(USERS_FILE):
        return pd.read_csv(USERS_FILE)
    return pd.DataFrame(columns=["username", "name", "password"])

def save_users(users_df):
    users_df.to_csv(USERS_FILE, index=False)

def register_user(username, name, password):
    users_df = load_users()
    if username in users_df["username"].values:
        return False  # username taken
    hashed_pw = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    new_row = pd.DataFrame([[username, name, hashed_pw]], columns=["username", "name", "password"])
    updated = pd.concat([users_df, new_row], ignore_index=True)
    save_users(updated)
    return True

def get_authenticator():
    users_df = load_users()
    credentials = {"usernames": {}}
    for _, row in users_df.iterrows():
        credentials["usernames"][row["username"]] = {
            "name": row["name"],
            "password": row["password"]  # <- must be bcrypt hash
        }

    return stauth.Authenticate(
        credentials,
        cookie_name="portfolio_app",
        key="portfolio_key",
        cookie_expiry_days=30
    )


def login(authenticator):
    """Sidebar login that rejects a saved cookie for an account that no longer exists."""
    name, auth_status, username = authenticator.login("Login", "sidebar")

    if auth_status and username not in authenticator.credentials["usernames"]:
        # streamlit-authenticator 0.2.2 trusts the cookie without checking the user list
        try:
            authenticator.cookie_manager.delete(authenticator.cookie_name)
        except KeyError:
            pass
        st.session_state["logout"] = True  # stops the cookie being read again
        for key in ["name", "username", "authentication_status"]:
            st.session_state[key] = None
        st.sidebar.warning("Your saved login is no longer valid. Please log in or register again.")
        name, auth_status, username = authenticator.login("Login", "sidebar")

    if not auth_status:
        st.session_state.pop("auth_status", None)
    return name, auth_status, username

def login_and_get_status():
    authenticator = get_authenticator()
    name, auth_status, username = login(authenticator)

    if auth_status:
        st.session_state.auth_status = True
        st.sidebar.success(f"Logged in as {name}")
        authenticator.logout("Logout", "sidebar")
    elif auth_status is False:
        st.sidebar.error("Incorrect username/password.")
    else:
        st.sidebar.info("Please log in.")

    return authenticator, auth_status, username
