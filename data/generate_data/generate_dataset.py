import pandas as pd

data = [
["MMCT","mumbai",18.969,72.819,"port"],
["PUNE","pune",18.528,73.874,"freight"],
["ST","surat",21.170,72.831,"freight"],
["BRC","vadodara",22.307,73.181,"freight"],
["ADI","ahmedabad",23.022,72.571,"freight"],
["RJT","rajkot",22.303,70.802,"freight"],
["JAM","jamnagar",22.470,70.066,"regional"],
["BVC","bhavnagar",21.764,72.151,"freight"],
["VRL","veraval",20.907,70.367,"regional"],
["GNC","gandhinagar",23.215,72.636,"regional"],
["NK","nashik",19.995,73.790,"freight"],
["MMR","manmad",20.253,74.438,"freight"],
["BSL","bhusawal",21.041,75.787,"major"],
["JL","jalgaon",21.007,75.566,"freight"],
["AWB","aurangabad",19.876,75.343,"regional"],
["NGP","nagpur",21.146,79.088,"major"],
["WR","wardha",20.745,78.602,"freight"],
["AMI","amravati",20.933,77.751,"regional"],
["AK","akola",20.705,77.008,"freight"],
["INDB","indore",22.719,75.857,"major"],
["BPL","bhopal",23.259,77.412,"major"],
["UJN","ujjain",23.179,75.784,"freight"],
["RTM","ratlam",23.334,75.037,"major"],
["KNW","khandwa",21.824,76.351,"freight"],
["ET","itarsi",22.614,77.762,"major"],
["JP","jaipur",26.912,75.787,"major"],
["UDZ","udaipur",24.585,73.712,"regional"],
["KOTA","kota",25.213,75.864,"major"],
["AII","ajmer",26.449,74.639,"freight"],
["VSG","vasco",15.395,73.814,"port"],
["MAO","madgaon",15.299,73.986,"freight"]
]

df = pd.DataFrame(data,columns=[
"station_code","city","lat","lon","type"
])

df.to_csv("rail_terminals.csv",index=False)

print("rail_terminals.csv created!")