import pandas as pd

edges = [
["MMCT","ST",263,3.5],
["ST","BRC",130,2],
["BRC","ADI",111,2],
["MMCT","VAPI",168,2.5],
["VAPI","ST",95,1.5],
["ST","BH",60,1],
["BH","BRC",70,1],
["BRC","ANND",35,0.5],
["ANND","ADI",65,1],
["PUNE","DD",75,1.5],
["DD","SUR",250,5],
["PUNE","MMR",260,5],
["MMR","BSL",150,3],
["BSL","AK",120,2.5],
["AK","NGP",250,5],
["NGP","WR",80,1.5],
["WR","ET",200,4],
["ET","BPL",90,2],
["BPL","UJN",180,3],
["UJN","RTM",110,2],
["RTM","ADI",300,5],
["INDB","UJN",60,1],
["INDB","RTM",140,3],
["JP","AII",135,2],
["AII","UDZ",290,5],
["JP","KOTA",240,4],
["KOTA","RTM",270,5],
["MMCT","PUNE",192,4],
["PUNE","SUR",300,6],
["SUR","KRD",120,2],
["KRD","STR",50,1],
["STR","PUNE",110,2],
["ADI","RJT",246,4],
["RJT","JAM",90,1.5],
["JAM","PBR",110,2],
["PBR","VRL",120,2],
["ADI","MSH",70,1],
["MSH","PNU",120,2],
["PNU","AII",350,6],
["NGP","JBP",270,5],
["JBP","ET",280,5],
]

df = pd.DataFrame(edges, columns=[
"from_station","to_station","distance_km","time_hr"
])

# duplicate reverse edges automatically
reverse = df.copy()
reverse[["from_station","to_station"]] = reverse[["to_station","from_station"]]

df = pd.concat([df, reverse], ignore_index=True)

df.to_csv("rail_edges.csv", index=False)

print("rail_edges.csv generated with", len(df), "edges")