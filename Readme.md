# Cipőképek automatikus osztályozása: technikai dokumentáció

## 1. A dokumentáció célja

Ez a dokumentáció a két mellékelt Jupyter Notebookban megvalósított
képosztályozó rendszert mutatja be:

1.  **ShoesClassifier.ipynb** -- cipőmárkák háromosztályos felismerése
    ResNet50 alapú neurális hálózattal.
2.  **Gender.ipynb** -- cipők férfi/női jellegének osztályozása ResNet50
    jellemzőkinyeréssel és Support Vector Machine (SVM) modellel,
    bizonytalansági tartománnyal.

A cél nem csupán a kód lépéseinek felsorolása, hanem annak bemutatása
is, hogy az egyes komponensek milyen feladatot látnak el, hogyan
kapcsolódnak egymáshoz, milyen eredményeket adtak a notebookok mentett
futásai, és milyen korlátokkal kell számolni.

> **Fontos:** a dokumentáció a notebookokban található implementációt és
> mentett kimeneteket írja le. Ahol a kódból módszertani korlát
> következik, azt külön megjegyzés jelzi; a dokumentáció nem állítja,
> hogy a modellek minden környezetben vagy minden cipőfotón azonos
> teljesítményt nyújtanak.

------------------------------------------------------------------------

## 2. A két megoldás áttekintése

  --------------------------------------------------------------------------
  Tulajdonság             Márkafelismerő             Férfi/női osztályozó
  ----------------------- -------------------------- -----------------------
  Notebook                `ShoesClassifier.ipynb`   `Gender.ipynb`

  Feladat                 3 márka felismerése        Férfi/női jelleg
                                                     becslése

  Osztályok               adidas, converse, nike     man, woman, uncertain

  Alapmodell              ResNet50                   ResNet50 + SVM

  ResNet50 szerepe        A neurális hálózat képi    Előre tanított feature
                          feature extractor és a     extractor
                          tanuló osztályozó alapja   

  Saját osztályozó        Dense rétegek, softmax     RBF kernelű SVM

  Bizonytalanság kezelése Nincs külön elutasítási    Küszöbértékes reject
                          kategória                  option

  Külön unisex predikció  Nincs                      Van
  --------------------------------------------------------------------------

A két notebook ugyanazt az alapötletet használja: egy ImageNet
adathalmazon előre tanított ResNet50 hálózat által megtanult képi
reprezentációkat alkalmazza cipőfotók elemzésére. A különbség az, hogy a
márkafelismerő a ResNet50-re épített neurális osztályozófejet tanítja,
míg a nemi jelleg osztályozója a ResNet50 által kinyert
jellemzővektorokra egy külön SVM modellt illeszt.

------------------------------------------------------------------------

# I. Márkafelismerés -- ShoesClassifier.ipynb

## 3. A feladat célja és felhasználási területe

A modell egy cipőről készült képet a következő három márka egyikébe
sorol:

-   **adidas**
-   **converse**
-   **nike**

A rendszer olyan képfeldolgozási feladatokra lehet alkalmas, ahol egy
képen látható cipő márkáját kell automatikusan megbecsülni. Például:

-   termékképek előzetes kategorizálása;
-   cipőfotók márka szerinti csoportosítása;
-   webáruház termékfeltöltési folyamatának támogatása;
-   kézi címkézés gyorsítása vagy ellenőrzése.

A modell **nem általános cipőfelismerő**: a notebookban szereplő három
márka között tanul dönteni. Más márkájú vagy nem cipőt ábrázoló képeknél
is valamelyik tanult osztályt fogja kiválasztani, ezért ilyen esetekre
külön ellenőrzés szükséges.

## 4. Adathalmaz és előkészítés

A notebook a cipőképeket egy Google Drive-on tárolt ZIP archívumból
tölti le, majd a `shoes_dataset` könyvtárba csomagolja ki.

A kódban használt fontos beállítások:

  Paraméter                              Érték
  -------------------------- -----------------
  Képméret                     240 × 240 pixel
  Batch size                                16
  Random seed                               42
  Osztályok száma                            3
  Notebookban talált képek                 600

A TensorFlow `image_dataset_from_directory` függvénye a
könyvtárstruktúra alapján rendeli a címkéket a képekhez. A notebook
mentett kimenete szerint az osztályok sorrendje:

``` python
class_names = ["adidas", "converse", "nike"]
```

Ennek megfelelően a numerikus címkék:

    Numerikus címke Osztály
  ----------------- ----------
                  0 adidas
                  1 converse
                  2 nike

### Adathalmaz felosztása

A notebook először a képek 80%-át tanítóhalmazként választja ki, a
maradék 20%-ot pedig ideiglenes halmazként használja. Az ideiglenes
halmazt batch-ek szerint két részre osztja validációs és teszthalmazra.

A mentett kimenet:

-   600 kép összesen;
-   480 kép a tanítóhalmazban;
-   120 kép az ideiglenes halmazban;
-   4 batch a validációs halmazban;
-   4 batch a teszthalmazban.

A 16-os batch méret mellett a mentett teszthalmaz 56 képet tartalmazott,
a validációs rész pedig 64-et.

**Módszertani megjegyzés:** a notebook a validációs/teszt felosztást
batch-ek alapján végzi. Ez nem garantálja az osztályok rétegzett
(stratified) eloszlását. Szigorúbb kísérlethez érdemes fájlszinten,
`stratify=labels` paraméterrel felosztani a képeket, majd a felosztott
listákból létrehozni a TensorFlow dataseteket. A tanító, validációs és
tesztképek elkülönítésének a modell értékelésekor végig következetesnek
kell maradnia.

## 5. A ResNet50 modell felépítése

### 5.1. Mi a ResNet50?

A ResNet50 egy 50 rétegből álló konvolúciós neurális hálózati
architektúra. A notebook az ImageNet adathalmazon előre betanított
súlyokat használja:

``` python
base_model = tf.keras.applications.ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(240, 240, 3)
)
```

-   `weights="imagenet"`: az ImageNet-en megtanult súlyok betöltése.
-   `include_top=False`: az eredeti ImageNet osztályozófej elhagyása.
-   `input_shape=(240, 240, 3)`: 240 × 240 méretű, háromcsatornás RGB
    bemenet.

A hálózat korábbi tanult rétegeit a notebook befagyasztja:

``` python
base_model.trainable = False
```

Ez azt jelenti, hogy a ResNet50 előre tanított paraméterei a tanítás
során nem módosulnak. A modell így a már megtanult vizuális jellemzőket
használja fel, miközben az új, cipőmárkákhoz tartozó osztályozófej
tanul.

### 5.2. A saját osztályozófej

A notebookban létrehozott modell felépítése:

``` python
inputs = layers.Input(shape=(240, 240, 3))

x = tf.keras.applications.resnet50.preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(3, activation="softmax")(x)
```

A rétegek szerepe:

1.  **Input:** fogadja a 240 × 240 méretű RGB képet.
2.  **preprocess_input:** a ResNet50 által elvárt előfeldolgozást végzi
    el.
3.  **ResNet50:** kinyeri a kép magasabb szintű vizuális jellemzőit.
4.  **GlobalAveragePooling2D:** a térbeli feature map-eket egy
    jellemzővektorrá tömöríti.
5.  **Dropout (0.4):** tanítás közben véletlenszerűen kikapcsol
    neuronokat, ezzel csökkentve a túlilleszkedés kockázatát.
6.  **Dense (128, ReLU):** a kinyert jellemzők alapján tanulja meg a
    márkák elkülönítését.
7.  **Dropout (0.3):** további regularizációt alkalmaz.
8.  **Dense (3, softmax):** három osztályhoz tartozó valószínűségi
    értékeket állít elő.

A softmax kimenete három értékből áll, amelyek összege 1. A legnagyobb
értékű kimenethez tartozó osztály lesz a modell előrejelzése.

### 5.3. Tanítási konfiguráció

``` python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

-   **Adam:** adaptív optimalizáló algoritmus.
-   **Learning rate:** 0.001.
-   **Sparse categorical crossentropy:** egész számokkal kódolt
    többosztályos címkékhez használt veszteségfüggvény.
-   **Accuracy:** a helyesen osztályozott minták aránya.

A notebook legfeljebb 300 epochot engedélyez, de a tanítást callbackek
szabályozzák:

-   `EarlyStopping`: leállítja a tanítást, ha a validációs veszteség 8
    epochon keresztül nem javul, és visszaállítja a legjobb súlyokat.
-   `ReduceLROnPlateau`: ha a validációs veszteség 3 epochon keresztül
    nem javul, a tanulási rátát a felére csökkenti, legalább `1e-6`
    értékig.
-   `ModelCheckpoint`: elmenti a legjobb validációs veszteséget adó
    modellt `model.keras` néven.
-   `TensorBoard`: naplózza a tanítási folyamatot.

## 6. Kiértékelés

A tesztelés során a modell minden képre három valószínűségi értéket ad.
A legnagyobb valószínűségű osztályt választjuk:

``` python
probs = model.predict(images, verbose=0)
predicted_classes = np.argmax(probs, axis=1)
```

A kiértékelés két fő eszköze:

-   **Classification report:** osztályonként megadja a precision, recall
    és F1-score értékeket.
-   **Confusion matrix:** megmutatja, hogy a tényleges osztályokból
    melyik előre jelzett osztályba hány kép került.

### 6.1. A notebook mentett teszteredményei

A feltöltött `ShoesClassifier.ipynb` mentett kimenete a következő
eredményeket tartalmazza:

  Mérőszám                         Eredmény
  ------------------------------ ----------
  Test loss                          0.4031
  Test accuracy (Keras)              85.71%
  Test accuracy (scikit-learn)       85.71%
  Tesztképek száma                       56

  Osztály                      Precision   Recall   F1-score   Support
  -------------------------- ----------- -------- ---------- ---------
  adidas                            0.82     0.82       0.82        17
  converse                          0.89     1.00       0.94        17
  nike                              0.85     0.77       0.81        22
  **Összesített accuracy**                          **0.86**    **56**

A precision azt mutatja meg, hogy az adott osztálynak megjósolt képek
mekkora része tartozik valóban oda. A recall azt mutatja, hogy az adott
valódi osztály képeinek mekkora részét találta meg a modell. Az F1-score
a precision és recall harmonikus átlaga.

### 6.2. Confusion matrix

![A márkafelismerő modell confusion
matrixa](shoe_classifier_documentation_assets/ShoesClassifier_cell7.png)

A mátrix sorai a tényleges, oszlopai a modell által előre jelzett
osztályokat mutatják. A főátlóban találhatók a helyes predikciók.

A mentett mátrix alapján:

-   14 Adidas képet helyesen Adidasnak sorolt;
-   17 Converse képet helyesen Converse-nek sorolt;
-   17 Nike képet helyesen Nike-nak sorolt;
-   3 Adidas képet Nike-nak, 3 Nike képet Adidasnak, 2 Nike képet
    Converse-nek minősített.

A Converse osztály recall értéke 100%, vagyis a teszthalmaz mind a 17
Converse képét megtalálta. A Nike osztálynál a recall 77%, ezért ezen az
osztályon maradt a legtöbb kihagyott helyes felismerés.

### 6.3. Helyes és hibás példák vizualizációja

A notebook véletlenszerűen választ két helyesen és két hibásan
osztályozott példát minden előre jelzett márkához. A sorok a
**Predicted** címke szerint vannak csoportosítva, így az adott sorban
szereplő mindegyik képet ugyanabba a márkába sorolta a modell.

![Helyes és hibás
márkapredikciók](shoe_classifier_documentation_assets/ShoesClassifier_cell9.png)

A címkék jelentése:

-   `True`: a kép tényleges címkéje.
-   `Predicted`: a modell által becsült márka.
-   `CORRECT`: a két címke megegyezik.
-   `INCORRECT`: a két címke eltér.

Ez a vizualizáció segít megérteni, hogy a modell milyen képi megjelenésű
cipőket téveszt össze.

## 7. A márkafelismerő használata

A tanítás után egy új, megfelelően előkészített képet kell a modellnek
átadni. A következő példa a notebook modelljének bemeneti formátumát
követi:

``` python
import numpy as np
import tensorflow as tf

class_names = ["adidas", "converse", "nike"]

def predict_brand(image_path):
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(240, 240)
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]

    predicted_index = np.argmax(probabilities)

    return {
        "brand": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            name: float(probabilities[i])
            for i, name in enumerate(class_names)
        }
    }
```

Használat:

``` python
result = predict_brand("example_shoe.jpg")
print(result)
```

A `confidence` a kiválasztott osztály softmax kimenete. Ez nem
feltétlenül azonos a valódi, kalibrált statisztikai bizonyossággal; a
modell kimeneti valószínűségeként kell értelmezni.

------------------------------------------------------------------------

# II. Férfi/női jelleg osztályozása -- Gender.ipynb

## 8. A feladat célja és felhasználási területe

A második notebook egy cipő képéről becsüli meg, hogy az inkább férfi
vagy női kategóriába tartozik-e. A rendszer harmadik kimenetet is
használ: **uncertain**, vagyis bizonytalan.

A megoldás lehetséges felhasználási területei:

-   cipőfotók előzetes férfi/női kategorizálása;
-   termékkatalógusok támogatása;
-   képek automatikus csoportosítása;
-   olyan képek elkülönítése, amelyeknél a modell nem hoz kellően
    határozott döntést.

A modell a képek vizuális mintázataiból tanul, nem a termék hivatalos
gyártói vagy kereskedelmi besorolását olvassa ki. Ezért a `man` és
`woman` címkéket becslésként kell értelmezni. Az `uncertain` nem a
tanítóhalmazban megtanult harmadik valódi osztály, hanem egy döntési
szabály által létrehozott elutasítási kategória.

## 9. Adathalmaz és előkészítés

A notebook a képeket ZIP archívumból tölti le, majd a
`shoes_dataset/train` mappából olvassa be.

Fontos paraméterek:

  Paraméter                 Érték
  ------------- -----------------
  Képméret        240 × 240 pixel
  Batch size                   16
  Random seed                  42
  Osztályok            man, woman
  Képek száma                 340

A címkék sorrendjét a kód explicit módon rögzíti:

``` python
class_names = ["man", "woman"]
```

Így:

-   `0` = man;
-   `1` = woman.

A notebook 80%-ot használ tanításra (272 kép), a fennmaradó 68 képet
pedig validációs és tesztadatokra osztja. A mentett futásban 3
validációs batch és 2 teszt batch keletkezett, vagyis 48 validációs és
20 tesztkép.

**Módszertani megjegyzés:** itt is batch-ek alapján történik a
validációs és teszthalmaz szétválasztása. A `shuffle=True` önmagában nem
jelent garantált, osztályonként arányos rétegzett felosztást. A
megbízhatóbb méréshez célszerű explicit, stratifikált fájlszintű
felosztást alkalmazni.

## 10. ResNet50 mint jellemzőkinyerő

A notebook a ResNet50 modellt nem teljes osztályozóként használja, hanem
**feature extractor**, azaz jellemzőkinyerő szerepet ad neki.

``` python
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(240, 240, 3)
)
```

A `pooling="avg"` beállítás globális átlagolást alkalmaz, ezért a
ResNet50 minden bemeneti képhez egy rögzített hosszúságú jellemzővektort
állít elő.

### 10.1. Jellemzők kinyerése

``` python
def extract_features(dataset):
    X, y = [], []

    for images, labels in dataset:
        images = preprocess_input(images)
        features = base_model(images, training=False)
        X.append(features.numpy())
        y.append(labels.numpy())

    return np.concatenate(X), np.concatenate(y)
```

A függvény minden batch képeit előfeldolgozza, átadja a ResNet50-nek,
majd eltárolja a kinyert jellemzővektorokat és a hozzájuk tartozó
címkéket.

A három adathalmaz jellemzői:

``` python
X_train, y_train = extract_features(train_ds)
X_val, y_val = extract_features(val_ds)
X_test, y_test = extract_features(test_ds)
```

-   `X_train`, `y_train`: SVM tanítására;
-   `X_val`, `y_val`: a bizonytalansági küszöb kiválasztására;
-   `X_test`, `y_test`: a végső tesztelésre.

A ResNet50 itt nem tanul tovább a cipőadatokon; a notebook a már előre
tanult reprezentációkat használja.

## 11. SVM osztályozó

A jellemzővektorokra egy SVM modellt illesztünk:

``` python
svm_model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )
)

svm_model.fit(X_train, y_train)
```

A pipeline két egymás utáni lépésből áll:

1.  **StandardScaler:** a jellemzőket standardizálja, hogy azok
    összehasonlítható skálára kerüljenek.
2.  **SVC:** Support Vector Classifier, amely a férfi és női osztályok
    közötti döntési határt tanulja meg.

Az RBF kernel nemlineáris döntési határ tanulását teszi lehetővé. A
`C=1.0` a hibás besorolások büntetésének erősségét szabályozza, a
`gamma="scale"` pedig az RBF kernel skálaparaméterét automatikusan
határozza meg.

## 12. A döntési érték és a bizonytalansági tartomány

Az SVM `decision_function()` metódusa egy előjeles döntési értéket ad:

``` python
decision = svm_model.decision_function(features)
```

A notebook címkézési konvenciója:

-   negatív döntési érték → `man` irány;
-   pozitív döntési érték → `woman` irány;
-   a nullához közeli érték → a modell döntési határához közeli eset.

A döntési érték **nem valószínűség**. Nem úgy kell értelmezni, hogy
például a `0.8` 80%-os női valószínűséget jelent. Az előjel a besorolás
irányát, az abszolút érték pedig a döntési határtól való távolságot
jelzi.

### 12.1. Három kimenetű osztályozás

A notebookban szereplő függvény:

``` python
def classify_shoe(features, threshold=0.5):
    decision = svm_model.decision_function(features)

    if decision < -threshold:
        return "man"
    elif decision > threshold:
        return "woman"
    else:
        return "uncertain"
```

A küszöb kétoldali elutasítási tartományt határoz meg:

  Döntési érték                           Kimenet
  --------------------------------------- -----------
  `decision < -threshold`                 man
  `-threshold <= decision <= threshold`   uncertain
  `decision > threshold`                  woman

A nagyobb küszöb szélesebb bizonytalan tartományt jelent. Ilyenkor több
képet utasít el a modell, de a megmaradó elfogadott predikciók
pontossága javulhat. A kisebb küszöb több képet enged besorolni, viszont
több téves döntést is eredményezhet.

## 13. Küszöbérték finomhangolása validációs adatokkal

A notebook a küszöböt nem közvetlenül a tesztadatokon, hanem a
validációs halmazon vizsgálja.

A vizsgált küszöbök:

``` python
thresholds = np.arange(0, 2.1, 0.1)
```

Minden küszöbnél kiszámolja:

-   **Coverage:** a képek azon aránya, amelyeket a modell nem utasított
    el.
-   **Selective accuracy:** az elfogadott képek közötti helyes
    besorolások aránya.

A kódban:

``` python
accepted = np.abs(val_decisions) >= threshold
coverage = accepted.mean()

accuracy = np.mean(
    val_predictions[accepted] == y_val[accepted]
)
```

A küszöb kiválasztásakor a notebook legalább 70%-os coverage-et követel
meg, és az ilyen küszöbök közül a legmagasabb selective accuracy értékűt
választja.

A mentett futás eredménye:

  Mérőszám                          Eredmény
  ------------------------------- ----------
  Kiválasztott küszöb                    0.2
  Validation coverage                 70.83%
  Validation selective accuracy       91.18%

Ez a kiválasztott küszöb a validációs eredményeken alapul; a teszthalmaz
ettől elkülönülő végső értékelésre szolgál.

## 14. Teszthalmazon elért eredmény

A mentett notebook a kiválasztott `0.2` küszöböt alkalmazza a
teszthalmazon.

A teszthalmaz 20 képet tartalmazott. A mentett kimenet szerint:

-   Coverage: 60%;
-   elfogadott képek száma: 12;
-   bizonytalannak minősített képek száma: 8.

Az elfogadott 12 képre vonatkozó classification report:

  ---------------------------------------------------------------------------
  Osztály              Precision         Recall       F1-score        Support
  --------------- -------------- -------------- -------------- --------------
  man                       0.89           1.00           0.94              8

  woman                     1.00           0.75           0.86              4

  **Összesített                                       **0.92**         **12**
  accuracy az                                                  
  elfogadott                                                   
  képeken**                                                    
  ---------------------------------------------------------------------------

A 92%-os érték nem a teljes teszthalmazra vonatkozó accuracy, hanem csak
arra a 12 képre, amelyet a modell besorolt. A teljes teszthalmaz 40%-át
bizonytalannak jelölte.

### 14.1. A legbiztosabb és legbizonytalanabb tesztpéldák

A notebook a teszthalmaz képeit a memóriában tárolja, majd a döntési
értékek alapján választ példákat:

-   a legnegatívabb döntési értékek a legbiztosabb `man` irányú példák;
-   a legpozitívabb döntési értékek a legbiztosabb `woman` irányú
    példák;
-   a nullához legközelebbi értékek a legbizonytalanabb példák.

![SVM teszthalmaz
predikciói](shoe_classifier_documentation_assets/Gender_cell17.png)

A `Decision` értékek az SVM döntési függvényéből származnak, nem
százalékos valószínűségek.

## 15. Unisex képek osztályozása

A notebook külön betölti a `shoes_dataset/train/unisex` mappában
található képeket. Ezek nem részei a man/woman SVM tanításának; a már
betanított modellt alkalmazza rájuk.

A jellemzőkinyerés után:

``` python
X_unisex, _ = extract_features(unisex_ds)
unisex_decisions = svm_model.decision_function(X_unisex)
```

A kiválasztott küszöb alapján minden kép az alábbi kategóriák egyikét
kapja:

``` python
unisex_predictions = np.full(
    len(unisex_decisions),
    "uncertain",
    dtype=object
)

unisex_predictions[unisex_decisions < -threshold] = "man"
unisex_predictions[unisex_decisions > threshold] = "woman"
```

A notebook mentett futásának eredménye:

  Kimenet          Darabszám      Arány
  -------------- ----------- ----------
  man                     66     25.38%
  woman                  101     38.85%
  uncertain               93     35.77%
  **Összesen**       **260**   **100%**

![Unisex cipők SVM
besorolása](shoe_classifier_documentation_assets/Gender_cell23.png)

**Az eredmény értelmezésének korlátja:** az unisex mappában lévő
képekhez a notebook nem használ valódi `man` vagy `woman` címkéket a
kiértékeléshez. Ezért a fenti arányok a modell predikcióinak megoszlását
mutatják, nem pedig a besorolások pontosságát. Az `uncertain` itt is
elutasítási kategória.

## 16. A férfi/női osztályozó használata új képen

A notebookban szereplő `classify_shoe()` függvény egy már kinyert
feature vektort vár. Egy új kép esetén először ugyanazzal a ResNet50
előfeldolgozással kell jellemzőket kinyerni, majd átadni az SVM-nek.

``` python
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

def predict_gender_category(image_path, threshold=0.2):
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(240, 240)
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    image_array = preprocess_input(image_array)
    features = base_model(image_array, training=False).numpy()

    decision = float(svm_model.decision_function(features)[0])

    if decision < -threshold:
        prediction = "man"
    elif decision > threshold:
        prediction = "woman"
    else:
        prediction = "uncertain"

    return {
        "prediction": prediction,
        "decision": decision,
        "threshold": threshold
    }
```

Használat:

``` python
result = predict_gender_category(
    "example_shoe.jpg",
    threshold=0.2
)

print(result)
```

A példában a `base_model` és a `svm_model` már betanított, memóriában
lévő objektumok. Új munkamenetben ezeket előbb újra be kell tölteni vagy
a notebookban ismét létre kell hozni és betanítani. A notebook jelenlegi
kódja nem tartalmaz külön, teljes mentési és betöltési folyamatot az SVM
pipeline-hoz.

------------------------------------------------------------------------

# III. A két rendszer összehasonlítása és korlátai

## 17. Architektúrák összehasonlítása

### Márkafelismerő

``` text
Cipő kép
   |
   v
ResNet50 előfeldolgozás
   |
   v
ResNet50 (ImageNet súlyok, befagyasztva)
   |
   v
Global Average Pooling
   |
   v
Dropout
   |
   v
Dense(128, ReLU)
   |
   v
Dropout
   |
   v
Dense(3, Softmax)
   |
   v
adidas / converse / nike
```

### Férfi/női osztályozó

``` text
Cipő kép
   |
   v
ResNet50 előfeldolgozás
   |
   v
ResNet50 feature extractor
   |
   v
Jellemzővektor
   |
   v
StandardScaler
   |
   v
SVM (RBF kernel)
   |
   v
Döntési érték
   |
   +---- decision < -threshold ----> man
   |
   +---- decision > threshold ----> woman
   |
   +---- egyéb --------------------> uncertain
```

## 18. Fontos módszertani és technikai korlátok

### 18.1. Korlátozott adatmennyiség

A notebookokban 600, illetve 340 kép szerepel. Ez kísérleti vagy
prototípus célra használható, de a változatos valós környezet
lefedéséhez korlátozott adatmennyiség. A teljesítmény javításához
változatosabb képekre lehet szükség:

-   eltérő nézőpontok;
-   különböző fényviszonyok;
-   eltérő hátterek;
-   különböző cipőtípusok;
-   eltérő felbontás és képkivágás.

### 18.2. Adatfelosztás

A notebookokban a validációs és tesztadatok batch-ek alapján történő
szétválasztása nem garantálja az osztályok arányos reprezentációját. A
jövőbeli kísérletekhez ajánlott a fájlszintű, rétegzett felosztás,
például a scikit-learn `train_test_split(..., stratify=labels)`
használatával.

A teszthalmazt a modell és a küszöb kiválasztására nem szabad használni.
A tesztadat a végső, független értékelésre maradjon.

### 18.3. A softmax és az SVM döntési értéke nem ugyanaz

A márkafelismerő softmax kimenete osztályonkénti normalizált értékeket
ad. Az SVM ezzel szemben előjeles döntési értéket ad, amely nem
valószínűség.

Ezért: - a márkafelismerőnél a legnagyobb softmax kimenet választja ki
az osztályt; - a nemi jelleg osztályozónál a döntési érték előjele és a
küszöbtől való távolsága határozza meg a kimenetet.

### 18.4. A bizonytalan kategória értelmezése

A `Gender.ipynb` esetén az `uncertain` nem tanított harmadik osztály. Ez
egy reject option: a modell nem vállal döntést, ha a döntési érték a
küszöb által meghatározott tartományba esik.

A coverage és selective accuracy együtt értelmezendő: - magas coverage:
a modell sok képet besorol; - magas selective accuracy: a besorolt képek
között kevés a hiba; - a küszöb növelése jellemzően csökkenti a
coverage-et, miközben növelheti a besorolt képek pontosságát.

### 18.5. A nemi jelleg címkéinek jelentése

A `man` és `woman` kimenetek a tanítóadatok címkéihez igazodó vizuális
becslések. Nem bizonyítják a termék hivatalos célcsoportját, és nem
feltétlenül alkalmasak minden unisex vagy többféle célcsoportnak szánt
termék egyértelmű besorolására.

### 18.6. Új képek előfeldolgozása

A predikció során ugyanazt az előfeldolgozási folyamatot kell
alkalmazni, mint a tanításkor: - 240 × 240 képméret; - három RGB
csatorna; - a ResNet50 `preprocess_input` függvénye.

Eltérő előfeldolgozás esetén a modell más eloszlású bemenetet kap, ami
ronthatja az eredményt.

------------------------------------------------------------------------

## 19. Összefoglalás

A két notebook két különböző, de egymást kiegészítő képosztályozási
feladatot valósít meg.

A **ShoesClassifier** modell egy ResNet50 alapú neurális hálózattal
három cipőmárkát különít el. A notebook mentett teszteredménye 85.71%-os
accuracy 56 képen. A Converse osztályt találta meg a legmegbízhatóbban,
míg az Adidas és Nike között előfordult néhány tévesztés.

A **Gender** modell a ResNet50-et jellemzőkinyerőként használja, majd az
így kapott vektorokat egy RBF kernelű SVM osztályozza. A bizonytalansági
küszöb lehetővé teszi, hogy a modell ne kényszerüljön minden képnél
döntést hozni. A mentett futásban a validációs küszöb 0.2 lett, a
teszthalmazon 60%-os coverage mellett az elfogadott képek accuracy
értéke körülbelül 92% volt. A külön unisex adathalmazon a képek
25.38%-át man, 38.85%-át woman, 35.77%-át uncertain kategóriába sorolta.

Mindkét megoldás prototípusként jól szemlélteti az előre tanított
konvolúciós hálózatok felhasználását képosztályozásra. Valós alkalmazás
előtt azonban nagyobb és változatosabb adathalmazzal, rétegzett
adatfelosztással, valamint független tesztelési környezettel érdemes
tovább vizsgálni őket.

------------------------------------------------------------------------

## 20. A notebookokban használt főbb könyvtárak

  -----------------------------------------------------------------------
  Könyvtár                            Felhasználás
  ----------------------------------- -----------------------------------
  TensorFlow / Keras                  Képek betöltése, ResNet50, neurális
                                      hálózat, tanítás és kiértékelés

  NumPy                               Tömbök, címkék és predikciók
                                      kezelése

  Matplotlib                          Képek, confusion matrix és
                                      eredmények vizualizációja

  scikit-learn                        SVM, StandardScaler, classification
                                      report, confusion matrix, accuracy

  pandas                              Küszöbvizsgálati eredmények
                                      táblázatos kezelése

  gdown                               ZIP adathalmaz letöltése Google
                                      Drive-ról

  zipfile / os / shutil               Archívum kicsomagolása és
                                      fájlrendszer-kezelés
  -----------------------------------------------------------------------

## 21. Futtatási sorrend

A notebookok futtatásakor a cellákat sorrendben kell végrehajtani, mivel
több későbbi lépés korábban létrehozott változókra és modellekre épít.

**ShoesClassifier.ipynb:** 1. Adathalmaz letöltése és előkészítése. 2.
ResNet50 és osztályozófej felépítése. 3. Modell tanítása. 4. Tesztelés
és metrikák. 5. Helyes és hibás predikciók vizualizációja.

**Gender.ipynb:** 1. Adathalmaz letöltése és előkészítése. 2. ResNet50
feature extractor inicializálása. 3. Train, validation és test jellemzők
kinyerése. 4. SVM tanítása. 5. Küszöbvizsgálat validációs adatokon. 6.
Küszöb kiválasztása. 7. Teszthalmaz kiértékelése. 8. Tesztpredikciók
vizualizációja. 9. Unisex képek betöltése és osztályozása. 10. Unisex
predikciók vizualizációja.

## 22. Kísérletek és alternatív megközelítések

A fejlesztés során több különböző megközelítést és konfigurációt is kipróbáltam annak érdekében, hogy megtaláljam a feladathoz legmegfelelőbb megoldást.

A kísérleti implementációk, a korábbi modellváltozatok és az alternatív megközelítések az [`experiments` branchben](https://github.com/KISB4LU/ShoeClassification/tree/experiments) érhetők el.

A végleges megoldás kiválasztásakor elsősorban az alábbi szempontokat vettem figyelembe:

- A modell osztályozási teljesítménye.
- Az egyes kategóriákon elért eredmények.
- A modell általánosítási képessége.
- A megoldás komplexitása és gyakorlati használhatósága.

A kísérletek eredményei hozzájárultak a végleges modell kialakításához, valamint segítettek azonosítani az egyes megközelítések előnyeit és korlátait.
