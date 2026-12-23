"""Soutenance courte. Lancer depuis le dépôt avec python reports/soutenance_courte.py."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE as S
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN, MSO_AUTO_SIZE
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
import json

R = Path(__file__).resolve().parent
root = R.parent
D = root / "data/processed/train"
A = R / "assets"
deck = Presentation()
deck.slide_width, deck.slide_height = Pt(960), Pt(540)
authors = "Sahri Zaid  •  Lamkhalkhal Hicham  •  Mohamed Ait Kajate"
deck.core_properties.author = authors
deck.core_properties.title = "Zellige AI Studio | Soutenance du projet 5"
navy, ink, ivory, white = "092536", "103449", "FBF8F0", "FFFFFF"
teal, gold, light, gray, rule = "006E69", "FFBC56", "C4E4E1", "426174", "C6D6D2"
rgb = RGBColor.from_string
slides = []
with (root/"data/manifest.jsonl").open(encoding="utf8") as f:
    sources = {r["id"]:r for r in map(json.loads,f)}

def start(bg=ivory):
    global s
    s = deck.slides.add_slide(deck.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(bg)

def shape(x,y,w,h,col,kind=S.RECTANGLE,angle=0):
    q = s.shapes.add_shape(kind,*map(Pt,(x,y,w,h)))
    q.fill.solid()
    q.fill.fore_color.rgb = rgb(col)
    q.line.fill.background()
    q.shadow.inherit=False
    q.rotation=angle
    return q

def txt(t,x,y,w,h,sz=18,c=ink,b=False,font="Calibri",align="left",url=None):
    q=s.shapes.add_textbox(*map(Pt,(x,y,w,h)))
    f=q.text_frame
    f.auto_size=MSO_AUTO_SIZE.NONE
    f.margin_top=f.margin_bottom=f.margin_left=f.margin_right=0
    f.word_wrap=False
    f.vertical_anchor=MSO_ANCHOR.MIDDLE
    for i,line in enumerate(t.split("\n")):
        p=f.add_paragraph() if i else f.paragraphs[0]
        p.alignment={"left":PP_ALIGN.LEFT,"center":PP_ALIGN.CENTER,"right":PP_ALIGN.RIGHT}[align]
        p.space_before=p.space_after=Pt(0)
        p.line_spacing=1.01
        r=p.add_run()
        r.text=line
        r.font.name=font
        r.font.size=Pt(sz)
        r.font.bold=b
        r.font.color.rgb=rgb(c)
    if url:
        q.click_action.hyperlink.address=url
    return q

def pic(path,x,y,w,h,crop=None):
    q=s.shapes.add_picture(str(path),*map(Pt,(x,y,w,h)))
    if crop:
        left,top,right,bottom=crop
        q.crop_left=left/1440
        q.crop_top=top/900
        q.crop_right=1-right/1440
        q.crop_bottom=1-bottom/900
    return q

def photo(num,x,y,size):
    rec=sources["commons-"+str(num)]
    q=pic(D/(rec["id"]+".png"),x,y,size,size)
    q.click_action.hyperlink.address=rec["source_url"]
    return rec

def head(tag,title,dark=False):
    color=gold if dark else teal
    shape(44,31,15,15,color,S.STAR_8_POINT)
    txt(tag,70,25,760,25,13,color,True)
    txt(f"{len(deck.slides):02d}  /  09",822,25,94,25,13,color,True,align="right")
    txt(title,43,64,886,54,32,white if dark else navy,True,"Georgia")

def arrow(x,y,w,rev=False,color=teal,h=15):
    q=shape(x,y,w,h,color,S.LEFT_ARROW if rev else S.RIGHT_ARROW)
    q.adjustments[0]=.2
    q.adjustments[1]=.65

def talk(tag,seconds,key,script,link,source):
    slides.append((tag,seconds,key,script,link))
    who=['Zaid','Hicham','Mohamed'][(len(slides)-1)//3]
    s.notes_slide.notes_text_frame.text=(
        f"{who}   /   {seconds} s   /   {key}\n\n{script}\n\n{link}\n\nRepères pour les questions\n{source}"
    )

start(navy)
rec=photo(49717188,503,0,457)  # full-height photo panel below
q=s.shapes[-1]
q.height=Pt(540)
q.crop_left=q.crop_right=(1-457/540)/2
shape(499,0,4,540,gold)
txt("PROJET 5     /     INTELLIGENCE ARTIFICIELLE",40,36,445,25,13,gold,True)
txt("Zellige AI Studio",38,111,461,67,43,white,True,"Georgia")
txt("Du texte au zellige marocain",40,192,453,39,25,light,True)
txt("Comment adapter Stable Diffusion 1.5\navec seulement 15 photos d’entraînement ?",40,249,455,74,20,white)
shape(41,365,48,3,gold)
txt("Sahri Zaid   ·   Lamkhalkhal Hicham\nMohamed Ait Kajate",40,384,442,60,17,white,True)
txt("Année universitaire 2026–2027",40,473,435,23,14,light)
shape(503,509,457,31,navy)
txt("Photo recadrée  ·  Dimitry B.  /  Wikimedia Commons  /  CC BY 2.0",511,512,442,24,11,white,align="center",url=rec["license_url"])
talk("Le défi",15,"Texte → zellige",
    "Bonjour. Nous sommes Zaid, Hicham et Mohamed. Nous allons vous présenter Zellige AI Studio, une application qui crée des images de zellige marocain à partir d’un texte.",
    "Regardez les couleurs et la forme de cette étoile.",
    f"Photo d’entraînement, recadrée et redimensionnée. {rec['title']} · {rec['author']} · {rec['source_url']} · {rec['license_url']}")

start()
head("INTRODUCTION GÉNÉRALE","Du motif traditionnel à l’image générée")
rec=photo(22960536,586,145,326)
txt("Ismael zniber  ·  Wikimedia Commons  ·  CC BY-SA 3.0",572,475,353,28,12,gray,align="center",url=rec["license_url"])
txt("Le zellige marocain",44,149,520,36,23,teal,True)
txt("Les artisans assemblent des pièces de céramique\némaillée pour former des motifs géométriques.",44,195,534,63,19,ink)
shape(44,285,66,3,"CA8123")
txt("Comment retrouver ces couleurs et ces\nsymétries à partir de quelques mots ?",44,309,535,83,23,navy,True,"Georgia")
txt("Nous avons adapté Stable Diffusion 1.5 avec LoRA\nen gardant les poids du modèle de base.",44,413,535,66,19,teal,True)
talk("L’introduction",40,"Une couleur et une forme",
    "Prenez cette rosace. Dire « bleu et ocre » précise les couleurs. Demander des formes symétriques autour du centre ajoute une contrainte géométrique. Peut-on apprendre ces détails à un modèle avec peu de photos ? Nous avons choisi LoRA pour adapter Stable Diffusion sans le réentraîner entièrement.",
    "Pour répondre à cette question, nous avons suivi trois étapes.",
    f"Photographie du jeu d’entraînement, recadrée et redimensionnée. {rec['title']} · {rec['author']} · {rec['source_url']} · {rec['license_url']}")

start(navy)
head("PLAN DE LA SOUTENANCE","Préparer, adapter, générer",True)
for i,(title,detail) in enumerate([
    ("Préparer","Comment choisir et légender les photos de zellige ?"),
    ("Adapter","Comment entraîner la LoRA et obtenir six versions ?"),
    ("Générer","Comment créer une image et vérifier le résultat ?")]):
    y=165+106*i
    shape(46,y,865,1,"436272")
    txt(f"0{i+1}",46,y+13,83,74,32,gold,True,"Georgia")
    txt(title,143,y+12,196,75,26,white,True)
    txt(detail,356,y+13,557,74,19,light)
shape(46,483,865,1,"436272")
talk("Le plan",20,"Préparer → adapter → générer",
    "Nous allons d’abord montrer comment nous avons préparé les photos. Ensuite, nous expliquerons l’entraînement de la LoRA. Enfin, nous suivrons une demande dans l’application et nous examinerons l’image obtenue.",
    "Hicham, comment avons-nous choisi nos images ?",
    "Les données figurent sur la diapositive 4, l’entraînement sur les diapositives 5 et 6, puis l’application et le bilan sur les diapositives 7 à 9.")

start()
head("LES DONNÉES","21 photos de zellige, deux usages")
rec=photo(62178640,44,143,306)
txt("Carlos ZGZ  ·  Wikimedia Commons  ·  CC0",44,454,340,25,12,gray,url=rec["license_url"])
txt("Une photo, une légende",393,137,513,39,23,teal,True)
txt("« Une rosace bleue et blanche entourée\nde carreaux verts et bruns. »",393,187,537,65,21,ink,False,"Georgia")
txt("Wikimedia Commons    /    Licence vérifiée    /    512 × 512",394,260,524,30,15,gray)
for i in range(21):
    shape(395+i*24+(6 if i>=15 else 0),321,19.8,25,teal if i<15 else "CF8929")
txt("15 pour apprendre",394,352,340,42,23,teal,True)
txt("6 pour tester",743,352,178,42,21,"855006",True,align="right")
txt("Les photos de test restent à part pour vérifier\nsi le modèle sait créer de nouveaux motifs.",394,407,526,64,19,ink)
talk("Les données",35,"21 = 15 + 6",
    "Nous avons retenu 21 photos de Wikimedia Commons. Pour chacune, nous avons vérifié la licence et décrit les formes et les couleurs. Ici, on voit une rosace bleue et blanche. Nous avons écarté les doublons et séparé les motifs proches par groupes. Quinze photos servent à apprendre. Les six autres sont réservées au test final.",
    "Que fait la LoRA à partir de ces photos et de leurs légendes ?",
    f"Légende résumée en français. Les légendes d’origine sont en anglais. Chaque rectangle représente une photo. {rec['title']} · {rec['author']} · {rec['source_url']} · {rec['license_url']}")

start()
head("L’ENTRAÎNEMENT","Qu’apprend la LoRA ?")
txt("Stable Diffusion 1.5 garde ses poids d’origine.",44,123,860,44,23,gray)
shape(44,202,210,120,"E2EFE9")
txt("Photo + légende",45,213,208,38,20,teal,True,align="center")
txt("On ajoute du bruit\nà l’image encodée.",45,253,208,60,17,ink,align="center")
arrow(260,255,62)
shape(329,202,297,120,navy)
txt("UNet",330,209,294,42,24,white,True,align="center")
txt("Il estime le bruit à partir\nde l’image et du texte.",330,252,294,58,17,white,align="center")
arrow(633,255,65)
shape(705,202,210,120,"E2EFE9")
txt("Erreur",705,213,210,38,20,teal,True,align="center")
txt("On compare le bruit\nestimé au bruit ajouté.",705,253,210,60,17,ink,align="center")
shape(329,355,297,52,gold)
txt("Adaptateur LoRA",329,355,297,52,20,navy,True,align="center")
shape(476,322,3,33,"BF7619")
shape(809,322,3,60,teal)
arrow(633,374,179,True)
txt("Mise à jour",649,338,149,28,15,teal,True,align="center")
txt("Seuls les poids de l’adaptateur sont ajustés à chaque étape.",44,452,874,49,21,teal,True,align="center")
talk("La méthode",45,"Estimer → corriger",
    "LoRA ajoute de petits groupes de paramètres au modèle. Suivez les flèches. On ajoute du bruit à une représentation de la photo. Le UNet utilise la légende et l’image bruitée pour estimer ce bruit. Nous comparons sa réponse au bruit ajouté. L’erreur sert à ajuster uniquement la LoRA. On peut ensuite sauvegarder ces réglages dans un petit fichier appelé adaptateur.",
    "Combien de versions de cet adaptateur avons-nous gardées ?",
    "Dans zellige_lora/train.py, les projections d’attention du UNet reçoivent la LoRA. Le VAE encode l’image. L’encodeur de texte représente la légende. Leurs poids restent gelés. Le pilote de rang 4 compte 797 184 paramètres entraînables.")

start(navy)
head("LES ADAPTATEURS","Trois rangs, deux sauvegardes par rang",True)
txt("Le rang fixe la taille de la LoRA. Un checkpoint enregistre ses poids à une étape donnée.",44,125,890,44,18,light)
for x,w,t in [(44,142,"RANG"),(204,175,"125 ÉTAPES"),(459,175,"250 ÉTAPES"),(691,218,"TAILLE PAR FICHIER")]:
    txt(t,x,201,w,25,14,light,True,align="left" if x==44 else "center")
for i,(rank,mb) in enumerate([(4,"3,08"),(8,"6,12"),(16,"12,20")]):
    y=260+62*i
    txt(f"Rang {rank}",44,y-21,140,42,22,white,True)
    shape(181,y-1,442,2,"629292")
    for x in (292,546):
        shape(x-13,y-13,26,26,gold,S.DIAMOND)
    shape(704,y-6,24*(2**i),12,"4DC4B4")
    txt(mb+" Mio",808,y-19,105,38,17,white,True,align="right")
shape(44,431,870,1,"486574")
txt("3 × 2 = 6 adaptateurs",43,449,475,52,27,gold,True)
txt("750 mises à jour au total",536,451,378,49,20,white,True,align="right")
talk("Les six versions",40,"3 rangs × 2 sauvegardes",
    "Lisez chaque ligne de gauche à droite. Au rang 4, nous sauvegardons l’adaptateur après 125 mises à jour, puis nous poursuivons jusqu’à 250. Même principe aux rangs 8 et 16. Cela donne six fichiers pour trois entraînements. On constate qu’au rang 16 le fichier est environ quatre fois plus gros qu’au rang 4. La qualité reste à comparer.",
    "Mohamed va montrer comment choisir un de ces fichiers pour créer une image.",
    "Le pilote séparé au rang 4 a pris 468,3 s au total sur Tesla T4, dont 396,5 s de calcul. Campagne courte = 3 × 250 mises à jour. Configuration dans configs/experiment_fast.json. Tailles du notebook Colab calculées en Mio.")

start()
head("L’APPLICATION","Du PC au GPU, puis retour à l’écran")
pic(A/"02_generateur.png",44,137,347,381.1,(252,160,842,808))
txt("PC",425,146,178,32,15,teal,True)
txt("GOOGLE COLAB",722,146,192,32,15,teal,True)
shape(425,192,150,89,navy)
txt("Streamlit",425,194,150,41,19,white,True,align="center")
txt("Description",425,231,150,35,16,light,align="center")
arrow(583,228,127)
txt("Pinggy",578,189,136,35,16,teal,True,align="center")
txt("HTTPS",578,249,136,31,14,gray,align="center")
shape(721,192,192,89,navy)
txt("FastAPI",721,194,192,41,19,white,True,align="center")
txt("Requête vérifiée",721,231,192,35,16,light,align="center")
shape(809,286,16,43,teal,S.DOWN_ARROW)
shape(721,334,192,92,"D9EDE6")
txt("GPU Tesla T4",721,336,192,41,19,teal,True,align="center")
txt("Modèle + LoRA",721,375,192,38,16,navy,align="center")
arrow(583,372,127,True)
txt("Image PNG",579,332,136,35,16,teal,True,align="center")
shape(425,334,150,92,"D9EDE6")
txt("Résultat",425,335,150,41,19,teal,True,align="center")
txt("À télécharger",425,374,150,38,16,navy,align="center")
txt("L’intensité règle l’influence de la LoRA\npendant la création de l’image.",425,448,500,63,18,ink,True)
talk("Le trajet de l’image",40,"Décrire → générer → afficher",
    "Sur le PC, on écrit une description dans Streamlit, on choisit un adaptateur et on règle son intensité. Pinggy transmet la demande à notre API dans Colab. FastAPI vérifie la requête et le GPU Tesla T4 génère l’image avec l’adaptateur choisi sur Google Drive. L’image revient dans Streamlit, où on peut la télécharger.",
    "Voici un résultat que nous avons enregistré dans Colab.",
    "Exemple de réglages pour une démonstration rapide avec une session active. Une image, 10 étapes de génération, graine 42 et intensité 0,8. Les étapes de génération servent à construire une image. Les étapes d’entraînement servent à modifier les poids. La capture montre le formulaire, pas la demande de la diapositive suivante.")

start()
head("RÉSULTAT OBSERVÉ","Du bleu et de l’ivoire, mais peu d’étoiles")
pic(A/"sortie_colab_30.png",44,139,342,342)
txt("Image générée dans Colab   ·   512 × 512",44,489,370,24,13,gray)
txt("DEMANDE RÉSUMÉE",425,133,479,30,14,teal,True)
txt("« Zellige bleu cobalt, turquoise et ivoire,\navec des étoiles à huit branches. »",425,170,504,68,19.5,navy,False,"Georgia")
txt("Rang 16    /    Checkpoint 250    /    Intensité 0,8",425,252,492,27,16,gray)
txt("30 étapes de génération    /    Graine 42    /    6,61 s",425,280,499,27,16,gray)
shape(425,327,484,1,rule)
txt("Ce qu’on observe",425,341,475,34,20,teal,True)
txt("Le bleu et l’ivoire dominent. On distingue\nsurtout des carrés et des croix.",425,378,505,56,18,ink)
txt("Pour choisir le meilleur adaptateur, il reste à\ncomparer les six avec le même texte et la même graine.",425,449,512,63,16.5,ink,True)
talk("Le résultat",35,"Couleurs visibles, étoiles imprécises",
    "Nous avions demandé des étoiles à huit branches. L’image a pris 6,61 secondes à générer dans Colab. Le bleu et l’ivoire sont bien visibles. En revanche, regardez les carreaux au centre. On reconnaît surtout des carrés et des croix. Sur cet essai, les couleurs sont plus fidèles que les formes.",
    "Que pouvons-nous conclure de cet essai ?",
    "Image sauvegardée dans colab/zellige_gpu_inference.ipynb, cellules 9 et 10 (index Python). Le temps de 6,61 s concerne cet essai Colab. Il exclut le réseau. Les contrôles locaux donnent 18 réussites et un test ML facultatif ignoré. Évaluer ensuite la fidélité au texte, le coût et les ressemblances avec les photos d’entraînement.")

start(navy)
head("CONCLUSION GÉNÉRALE","Ce que nous avons appris",True)
for i,(title,detail) in enumerate([
    ("La réalisation","Avec 15 photos d’entraînement, nous avons obtenu\nsix adaptateurs utilisables dans l’application."),
    ("La limite","Sur l’essai présenté, les couleurs sont reconnaissables.\nLes étoiles à huit branches restent difficiles à distinguer."),
    ("La prochaine étape","Comparer le modèle de base et les six adaptateurs\navec les mêmes descriptions et les mêmes graines.")]):
    y=147+i*94
    shape(45,y+20,15,15,gold,S.DIAMOND)
    txt(title,78,y,236,57,21,white,True)
    txt(detail,322,y-2,596,61,19,light)
shape(45,430,865,1,"486574")
txt("Merci pour votre attention",45,452,865,51,24,gold,True,"Georgia")
talk("La conclusion",30,"Bilan → limite → prochaine étape",
    "En conclusion, nous avons créé une application qui génère des mosaïques avec six adaptateurs au choix. Notre exemple montre la difficulté de respecter une géométrie précise. Pour choisir le meilleur adaptateur, il faut encore comparer la fidélité au texte, le coût et le risque de surapprentissage.",
    "Merci pour votre attention. Nous sommes prêts à répondre à vos questions.",
    "Comparer aussi avec le modèle de base. Réserver les six photos de test à l’évaluation finale. Aucun classement définitif n’a encore été établi.")

deck.save(R/"Zellige_soutenance_9_diapos.pptx")

# Aide-mémoire hors ligne, imprimable sur une feuille.
for alias,file in [('C','calibri'),('B','calibrib'),('G','georgiab')]:
    fm.registerFont(TTFont(alias,'C:/Windows/Fonts/'+file+'.ttf'))
c=Canvas(str(R/'Zellige_memo_oral_9_diapos.pdf'),pagesize=A4)
c.setTitle("Zellige AI Studio | Aide-mémoire de soutenance")
c.setAuthor(authors)
def write(x,y,t,font='C',size=12,col=ink):
    assert fm.stringWidth(t,font,size)+x<575,(t,x+fm.stringWidth(t,font,size))
    c.setFillColorRGB(*[v/255 for v in bytes.fromhex(col)])
    c.setFont(font,size)
    c.drawString(x,A4[1]-y,t)
write(30,39,"Zellige AI Studio",'G',23,navy)
write(30,63,"AIDE-MÉMOIRE ORAL     /     5 MIN ENVIRON     /     3 DIAPOSITIVES PAR PERSONNE",'B',12,teal)
oral = [
    "Bonjour. Nous sommes Zaid, Hicham et Mohamed. Notre application transforme une description en image de zellige marocain.",
    "Sur cette rosace, observez le bleu, l’ocre et la symétrie. Comment les retrouver avec quelques mots ? Nous avons adapté Stable Diffusion 1.5 grâce à LoRA.",
    "Nous présenterons le choix des photos, l’entraînement des adaptateurs, puis la génération et l’analyse d’une image.",
    "Sur 21 photos de Wikimedia Commons, 15 servent à apprendre et 6 au test final. Nous avons vérifié les licences et les légendes, puis écarté les doublons.",
    "Le UNet estime le bruit ajouté à l’image à partir de sa légende et de l’image bruitée. Nous utilisons l’erreur pour ajuster uniquement les poids de la LoRA.",
    "Le rang fixe la taille de la LoRA. Aux rangs 4, 8 et 16, nous avons sauvegardé les poids après 125 puis 250 mises à jour. Cela donne six adaptateurs.",
    "Streamlit envoie la description et les réglages via Pinggy à FastAPI. Le GPU de Colab génère l’image, qui revient sur le PC. L’intensité règle l’influence de la LoRA.",
    "En 6,61 secondes, Colab a produit cette mosaïque. Le bleu et l’ivoire ressortent. Au centre, on voit surtout des carrés et des croix à la place des étoiles demandées.",
    "L’application génère du zellige, mais la géométrie reste difficile à respecter. Pour choisir un adaptateur, nous devons comparer les six et le modèle de base à texte et graine identiques.",
]
y=90
for i,(title,duration,cue,body,transition) in enumerate(slides):
    speaker=['Zaid','Hicham','Mohamed'][i//3]
    write(30,y,f"0{i+1}   {speaker}  ·  {duration} s",'B',12,teal)
    write(168,y,cue,'B',13,navy)
    ls=simpleSplit(oral[i],'C',11,531)
    assert len(ls)<=5
    for j,l in enumerate(ls):
        write(30,y+15+j*13,l,'C',11)
    write(30,y+15+len(ls)*13+2,transition,'B',11,teal)
    c.setStrokeColorRGB(.83,.87,.87)
    y+=44+len(ls)*13
    c.line(30,A4[1]-y+14,562,A4[1]-y+14)
assert y<=747, y
write(30,744,"En cas de blanc, montrez un détail du schéma et expliquez son rôle.",'B',14,navy)
write(30,766,"Si Colab se déconnecte, passez à la diapo 8. L’image provient d’un essai enregistré.",'C',12)
write(30,788,"Pour parler du coût, le pilote de rang 4 a duré 468,3 s au total sur Tesla T4.",'C',12)
write(30,810,"Pour parler du surapprentissage, cherchez des copies ou une perte de diversité.",'C',12)
c.save()
