// IA de prédiction du risque d'incendie : vérification, test de détection, archive à déployer.
pipeline {
    agent any

    options {
        timeout(time: 30, unit: 'MINUTES')
        disableConcurrentBuilds()
    }

    environment {
        PROXY = 'http://proxy-web.univ-fcomte.fr:3128'
        PY = "${env.WORKSPACE}/.venv/bin/python"
    }

    stages {
        stage('Préparation') {
            steps {
                // pas de paquet python3-venv sur l'agent : environnement sans pip, puis pip installé à part
                sh 'python3 -m venv --clear --without-pip .venv'
                withEnv(["http_proxy=${env.PROXY}", "https_proxy=${env.PROXY}"]) {
                    sh '''"$PY" -c "import urllib.request as u; u.urlretrieve('https://bootstrap.pypa.io/get-pip.py', '.venv/get-pip.py')" '''
                    sh '"$PY" .venv/get-pip.py --no-cache-dir'
                    // processeur de l'agent sans x86-64-v2 : NumPy 2.4 et plus ne s'y charge pas
                    sh '"$PY" -m pip install --no-cache-dir "numpy<2.4" -r requirements.txt'
                }
            }
        }
        stage('Compilation') {
            steps {
                sh '"$PY" -m py_compile *.py'
            }
        }
        stage('Tests') {
            steps {
                sh '"$PY" predire.py --csv donnees_simulees.csv --meteo-csv meteo_simulee.csv'
                // tester_feu.py affiche le résultat sans échouer : on vérifie ce qu'il affiche
                sh '"$PY" tester_feu.py > resultat.txt; cat resultat.txt; grep -q "^Sans feu.*False" resultat.txt && grep -q "^Avec feu.*True" resultat.txt'
            }
        }
        stage('Livrable') {
            steps {
                sh 'rm -rf livraison && mkdir livraison && git archive --format=tar.gz -o livraison/ia.tgz HEAD'
                archiveArtifacts artifacts: 'livraison/*', fingerprint: true
            }
        }
    }
}
