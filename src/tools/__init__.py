from src.tools.search_recipes import search_recipes
from src.tools.update_user_card import update_user_card
from src.tools.web_search import web_search_cooking

ALL_TOOLS = [search_recipes, update_user_card, web_search_cooking]

__all__ = ["ALL_TOOLS", "search_recipes", "update_user_card", "web_search_cooking"]
