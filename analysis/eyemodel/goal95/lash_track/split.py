import pickle
D,v=pickle.load(open("final.pkl","rb"))
pickle.dump({c:D[c] for c in D if c!=3},open("maps_dev_clips1235.pkl","wb"));pickle.dump({3:D[3]},open("maps_HELDOUT_clip4.pkl","wb"))
