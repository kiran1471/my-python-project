#raw stock delivery data
raw_delivery = [
    ("Apple", 0.75, 50),
    ("Banana", 0.40, 100),
    ("Milk", 2.50, 15),
    ("bread", 1.80, 20),
    ("Apple", 0.75, 30),
]

#customer shopping cart
shopping_cart = ["Apple", "Apple", "Milk", "Dragonfruit", "Bread"]

#1. build the inventory
def build_inventory(raw_delivery):
    

    for item in raw_delivery:
        name = item[0]
        price = item[1]
        quantity = [2]

        if name in inventory:
            inventory[name]["stock"] += quantity

        else:
            inventory[name] = {
                "price": price,
                "stock": quantity
            }
    return inventory

inventory = {}
build_inventory(raw_delivery)

print("Inventory: ")
print(inventory)

#2.process the shopping cart
receipt = []

for product in shopping_cart:

    if product not in inventory:
        print(product, "is not carried in this store")
    elif inventory[product]["stock"] == 0:
        print(product, "is sold out!")
    else:
        price = inventory[product]["price"]
        inventory[product]["stock"] -= 1
        receipt.append((product, price))

#3. print the receipt
print("\nReceipt:")
total = 0

for item in receipt:
    total += item[1]

print("total price = ", total)


#push this on github
