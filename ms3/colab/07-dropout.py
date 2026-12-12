# @title 7 · DeBERTa training ablation · keep dropout off in the frozen backbone
import importlib, zlib

# Same registered training rows, seed, rank, learning rates and 16 steps.
# The frozen backbone stays in evaluation mode, while LoRA and the head still receive gradients.
adapter_source = zlib.decompress(base64.b64decode(
    'eNqdWt1z2zYSf9dfweM9HFhTtOUmaUZz7Izbc+c6k2s6qXt9UDQYigQlVhTJAKRtJfX/frsLgARlSW7PDzY/dheL/fjtLmjf938oWi/x1C4pSy'
    '/JkqYV0qsrr90ILyvuhVTCS+TOq3N6JMW6UEAiMm8lqnSzS+Q28n1/UuyaWoIkuW4S4LH3v6u6muSy3nlN0m7KYuWZFz/DrSWSSZXVu/5OTDRH'
    'ZGm1HkW75/2aXqIGBQ7IPz2IilfdTsgiRTpzaaiypE0s5fcffry7/fDjjXlV1mlS8lWiRFlUwhLJuqsykRkaEi7uk7JL2p7E2I13DUgXvJF1nY'
    'ceSFkXq1IYTuAp4HUBxjVsqtuB+sVn2PDN3d3tT3c/vv/Ji70vEw9+fFzJn3vSL5M9bP9jxD5mF8HHCLTLedK2FTz5hGv9/sc9/Qn8UHNmQjRK'
    'iO3/x72rMyGrlZDtMX7N+tun7f2wGtImRAweQe6PEXG5TKLCnev1celOyL1ZHmwpxirkZVKN5a3AN9tenpF+9TH6BcTdDNLZpz/uUcrTZDLJRO'
    '71C/MWIlO0iuHuytCrkp0I5rRauqmLVCgw/GJJD/JaUrSGHveKyiOOCBkyDtddKRQzrPizS9p0A8xSRHlXlnTLencukG8Zkryg5ylyzTZIcRSJ'
    'kqYRVcZYUbWMyBazZWBEaBnAX9WtZRikyKSAdP0vGvRWyloy//u6KzMiLjK0RL6nNC4T1Q7G8ci6vpZNr2LQ75GRmckcdGXsYVbV1FK0nay8BS'
    'rnUtL9QIwaa2lxTCssjYNkVzHIllZ7JPQycQ/0sb9rlB96uRTis+CZrJu6a+MfklJZr1l8qVcAKu4TyPZmT2nfaG8S+Ii8tQTvapl8X1d5sQ49'
    'CAmO77gJi/E9Vy2mc1akoJ869WpYRSW5AJOqWqqorSWEhVmyrJOM50UJG1TJvaBLV2ciHuS0AIgKjAmwpXqsgOUhpzOX7QFwczWhJzxErqIqqj'
    'UZUZR1swPvgicHnEYvQxAjApLRtQtV3clUYATDo0t0Az3eCNBZilQUDUpBII9wH4oxzXHpS6G6so3wlR9EEhla8diyIUqZK2VB0FL6kA7jxxKc'
    'riAO/WXg/c1V+D/v/3X77hedQ+ei/N8gDkJNpNumhqzRKQtlI8/BgiauhWoLyCYI0dhEDW2n34wpdlNULdIEhjMXCQQ5IUTVjJnsq6hq9oYaAr'
    'XpWmtOlvtfUP2naQlhN8XC4aNhxpENpQJ2NCIdSYt226yQTDxC7eX11iSC9p6JC3Y9e62fUDBF+BxSgbcb9Iti171PdIphIlKWDXbVjPAs0rEu'
    'EZQheRXfiV0NcJ3LJEW8YNGbqwGIQGUSpuuVI20rKqhtAAZp0ikorNorsa3HZEmqtkyrNOCjpXQZI/rdkyCB+1r7GMxyVAMr0M0FWjzdrupKHI'
    'Ggfn+bRAFQSl04otQAh98pwdMEYs53a4FDE/UUsC45THtH1yF4dr426dJEkoB2wCwm47ehhxHCk7LZJPHsjbm1KHkVmkVstYqNfC3TmmIMdXZt'
    'vWKgQeXv3h1oT1EHuGL9RskLwA+kqpVdCpvBkpIXsJ/MU9BCAcwDMnmyyNbCCEprkedFWsCOVeT9CtHebgqnhfuHApLdDmuR8YnX1HWJy1JXVu'
    '4jkmRjB18ClDmpObhWv9PZkdYSi07Pt+qKMrPNIdev7d57hAgAvW1MRpiyTJvOtHnUKjS6TRgaBGh7wW/4mgUYNw0A4qeuAOX4WibZ0i3cvaAa'
    'LbVnfkQe9HWhrryKhFdhc9h/vLBIcA4kf63EYyNSdBKVigRa08HaD6JYb1oLllBI2gJSyw4E8enKqK3XpwtuRwNJCn0zYFBdQQbWrA2iohU7UF'
    'tvjfZ5sAxRmJ0Zk3wX+WSQszt7V3+4gWIIUwqoBXURAgsNieua/VBt4LJ+QN855XExf6sd81BAv6L1LiqoGhBMgrbqtnqPACSJ2rrhhO0ZLyrA'
    'aMVcxOvXG+MJLYWKxiY0mZEZRGnTsSCi7sWEW++ueAjNqIHRC61uI3/xenY9f319tdQ8KJwLNAtw5QByLYOalawUwzdTKzKIsL8b6rTD9q13La'
    'avMDLRhsBcqBz9JEhCEEEusnPeyP3fBk+YEuyt9t6XYY0nW9wa2BUaDHTVtqcn0U2W7H5ji36NLz7FPdSqPnMAgUsJ96jrU3iMsgTUYtrIEdV0'
    'N3cCyz8T09eGH9oSnQQ8E2myj6OrWV9iEf9UP5rRjNLjDW9gWuFqk1y/fgMSBxyCR1RYLn2kMG3SoKuvm4hTnDggM06tIueBy6e7qLl3orca2q'
    'n5yT7LkWaKAxCbK5DQOwbyXGCP4GGV8QHCIXqgT+I67hWQwLu3jjToXLf0COdCjHu40RfwBJrbzzA9W8yxFQtgRCEYZUA77oscwRQ9FFQcQlfH'
    'EdAPQQXyW0iTfjZHaVR2tZAn+j2Y+EFCSHP0CdM9FrSzXTUdPBX2fjdtFTQ/W6xHse67I0wKhmMr2CT20VAPkArTnfoaeLGyt/sYoqR89c31dL'
    'uVvu5CYr/OczxegHvo6WIooUYBx8XPfhD9474/tK0qIuTsjX/B/PONpQ9h561l3TUwWKmvp9YB0/5gZXp9df1mNrv6xj+jhO4N4kOz7AcwqGVG'
    'yawPdKIP9Ic600glu6aERiup1oKVomJ2XMFcnF2/HfCxrKHjhOYAEGE/DOV2MEc7Y0XQgmZvgvEMbRKehLNg9OqZcebPtqpLrVPx+43ZhIiwqF'
    'CtZdgktzUWOBHfyU6MOWgXdLQBe7iKrkYvcSMQBiBh2Aq0bZA118FzrVS3QkowhbXZoliSjALZyegLtMtXby+01Pno7uJ6uXwmlDL4T9czrcLz'
    'WmZ/9j2C6/mXLRZy4ZcJhL/yl4tUq5uiuvbMTT+S+EhLX/bT/6lV0Kb9QlUV5V1F80hSRmoHQLvh5YwjkcF95mwSomwfXL56JtN0ZKb021KHQo'
    '544nj78RPmBbL156fI7h/XP8LkA9TK2PH3JmYubPUmnky0MEjYej2e18AOXVuUKkrLoqHIhJAEUGR9k3nxYi2cAWDhXniRYzzr3RwJ6iENMMDY'
    'kYg3eWvPsL4QLgIS458LWMbvHYUlut/v08HODNZCD7gGGTbsLw+F9S/I4GcENhIP0/R851svkbSwl0bnvGwQEXqvwTR52anNgSmMJQ9wgpjUGL'
    'H+VFs5QBs1rwMgIEw6zWoQvjoSk38tkd3el9ab0++LV8vTya03FonHFl16JLXGvesRi2ALKmWyZ/rJ6CD0sMs0JId95kup5555mR4ZkMHNQoh3'
    'sAyq05+7u9YNvQU11p+LhlmMCu9hEqTkCQI9uNyTf/QXAavq0okMHIuwT9zO7/usNeaB8tkW667ulBmCtiFJe2myslPR02SI5rrO8QThyGcHZk'
    '4foDKRDAhhUsY4x12YVuqlP3MKiVv4SpQ0MnBzFj+sJhSYzV++5KNb2zX28GhmTeh/9NG0lui4qj8kZaRjODRJlzZ7I+ew1Q+Osf4VH7jY6Dhg'
    'sP2xtsjVSnOeUOm8g8P+dJi9vM9nIEQLkwRH7nGJR3QM/jpS6cT/c3AzmrQBYo4hjBSk7dGZdYQ1R6BmqjMQZY8mWhPFI9F6rn0pWG9MiGrWgy'
    'Nk52QENB3PVqYn9wfsl2INKYLzFgJCOrcAtPBXe57i+CFpFoPuCKa3BFinRvhpiudt1IAKa6iFsFIvQycuni9q4f3yBy+cOC3tecOqrktmv18y'
    'wxnQqR4t823sRVdf0z2afdhqpD0CjvD+CTSzq8CxB34tQFt89ZWdIWwNB3jRAwJVcSh71NTilG62A4/NFfYQULFnODEbxY4lZ98bcLc3MO2Jnk'
    '5taHLcElDgH3jTG54P20IBw93QQ3BrM+xKzOVRbSw9gSoQm0/EvglRd6R1ozbEwReGTW6GRl7gSn17VGSD+w96Jmd/l/aLNvl7fjJCTo1+I1na'
    '9kbSqZAa2/fyjLGcsnN+Nnc+NYX6Jpic7e40EfR3J7d7Rv3el4ftn3hMRdN634FFb+kSmObPfYBNidrgB5uWY9WMZ8H4xOzY54oD5mAymQCIcY'
    '4b45y+sXBQsKg4N99Z6F8tEDXtv11EN3Ldoc1/pjfQ3ygIZ9Iy5jyrU84DhzNKsownhoX50ykeV/kA03kCtosHj/zr9oebX9/d8Q/v39+dFaBP'
    'oULz2Tc+/JQXmuPqzDHpCUnm+Ci0n5Djhf4o7KddlvjUrmot6fFZUXrsn5qxH0Tqz1h4aAP1hbegihEAXNggGjn0ByUp0+bj12o6l8NnEX1CDY'
    'knMp8Q6Nqed9HN+MghmPwPkeJ2lg=='
))
assert hashlib.sha256(adapter_source).hexdigest()=='a32a0f44eac1c9b7a1cf9640d5f5006f29f36598ad778163586d6f7c9d4f93a4'
Path(adapter.__file__).write_bytes(adapter_source)
adapter=importlib.reload(adapter)
if not (WORK/"deberta-lora-eval/result.json").exists():
    keep_incomplete("deberta-lora-eval")
    adapter.run(WORK,"deberta","cuda",freeze_dropout=True)
gc.collect()
torch.cuda.empty_cache()
original=json.loads((WORK/"deberta-lora/result.json").read_text())
without_dropout=json.loads((WORK/"deberta-lora-eval/result.json").read_text())
assert len(original["training_loss"])==len(without_dropout["training_loss"])==16
fig,(train_ax,eval_ax)=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
for result,label,color in [(original,"Dropout active","#5475A5"),(without_dropout,"Frozen dropout off","#18876C")]:
    points=pd.DataFrame(result["training_loss"])
    train_ax.plot(points.step,points.smooth_l1,"o-",label=label,color=color,markersize=3)
train_ax.set(xlabel="Optimizer step",ylabel="Smooth L1 training loss",title="DeBERTa LoRA ablation")
train_ax.grid(alpha=.2)
train_ax.legend()
values=[original["initial"]["selection_mae"],original["step16"]["selection_mae"],without_dropout["step16"]["selection_mae"]]
bars=eval_ax.bar(["Frozen head","LoRA dropout","LoRA eval"],values,color=["#888888","#5475A5","#18876C"])
eval_ax.bar_label(bars,fmt="%.4f",padding=3)
eval_ax.set(ylabel="Development MAE (band points)",title="Same 256 development essays",ylim=(0,max(values)*1.18))
plt.show()
print("Dropout-off GPU ablation complete:",{"baseline":values[0],"dropout_on":values[1],"dropout_off":values[2],
      "selected":without_dropout["adapter_selected"],
      "adapter_update":without_dropout["adapter_proof"]["selected_encoder_update_present"]})
