"""Scene labels for vlogmaker/scene.py: key -> English prompts (CLIP works best in English).
Run tools/make_scene_labels.py after editing to rebuild models/scene_labels.npz (dev only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlogmaker.scene_more import MORE  # noqa: E402

SCENES = {
    "birthday": ["a birthday party with a cake and candles", "a child blowing out candles on a birthday cake",
                 "birthday balloons and party decorations", "people singing happy birthday around a cake",
                 "a birthday cake with lit candles"],
    "christmas": ["a christmas tree with lights and ornaments", "santa claus", "christmas decorations at home"],
    "gifts": ["a child opening a gift box", "unwrapping presents with wrapping paper", "a child holding a new toy box"],
    "meal": ["a family eating a meal at the dining table", "a child eating food with a spoon", "a plate of food on a table",
             "a child eating noodles"],
    "restaurant": ["people eating at a restaurant", "a restaurant table with dishes"],
    "cafe": ["a cafe with coffee and dessert", "a drink and cake at a coffee shop"],
    "dessert": ["a child eating ice cream", "a child eating snacks", "cookies and sweets"],
    "cooking": ["cooking in the kitchen", "a child baking cookies", "a child helping to cook"],
    "playground": ["a child on a playground slide", "a child on a swing at the playground", "an outdoor playground"],
    "kids_cafe": ["an indoor playground for kids with a ball pit", "a kids play cafe with trampolines"],
    "park": ["a park with trees and grass", "a child walking in a park", "a child running on the grass"],
    "beach": ["a beach with sea and sand", "a child playing in the sand at the beach", "ocean waves"],
    "pool": ["a child swimming in a pool", "a water park"],
    "snow": ["a child playing in the snow", "a snowy landscape"],
    "car": ["a child sitting in a car seat", "the inside of a car while driving", "a view from a car window"],
    "bath": ["a child in a bathtub", "a child taking a bath with bubbles"],
    "sleeping": ["a child sleeping in bed", "a sleeping baby", "a child lying in bed under a blanket"],
    "arcade": ["an arcade game machine with lights", "a game center with many arcade machines"],
    "toy_store": ["a toy store with shelves full of toys", "a child shopping for toys in a store", "a child holding a board game box in a store"],
    "toys": ["a child playing with toys on the floor", "a child building with lego blocks", "a child playing with a toy car"],
    "drawing": ["a child drawing with crayons", "a child painting a picture", "a child doing crafts"],
    "book": ["a child reading a book", "a child studying at a desk"],
    "zoo": ["animals at the zoo", "a giraffe or elephant at the zoo", "a child looking at zoo animals"],
    "amusement": ["an amusement park ride", "a carousel", "a roller coaster"],
    "bike": ["a child riding a bicycle", "a child riding a scooter"],
    "dance": ["a child dancing", "a child singing and dancing"],
    "sports": ["a child playing a ball game", "a child exercising"],
    "music": ["a child playing the piano", "a child playing a musical instrument"],
    "tv": ["a child watching tv", "a child looking at a smartphone or tablet"],
    "hiking": ["hiking on a mountain trail", "a forest path"],
    "travel": ["people with suitcases traveling", "a tourist spot with tourists"],
    "shopping": ["a shopping mall", "a supermarket aisle"],
    "school": ["a kindergarten classroom", "children at school"],
    "night_view": ["city lights at night", "a night view"],
    **{k: v[0] for k, v in MORE.items()},
    # neutral catch-alls so nothing is forced into a scene
    "_none": ["a photo", "a blurry photo", "a room in a house", "a living room", "a close-up photo of a face",
              "a person", "a child", "a wall", "the floor", "a child in pajamas at home", "a child standing in a hallway",
              "a child playing at home", "a child holding a stick", "a child in patterned clothes",
              "a child looking down", "a kitchen", "a hallway in an apartment", "people sitting and talking",
              "an underground parking garage", "a parking lot with cars", "a child walking in a parking garage",
              "a shopping cart in a parking lot", "a shopping mall corridor", "an elevator", "a city street sidewalk",
              "a child walking on the floor at home", "a row of books on the floor", "a child walking indoors",
              "a child in a white fleece jacket", "a child wearing a fluffy winter jacket", "a child in a padded coat",
              "a child dancing on the street", "a child in a hoodie and jeans"],
}
