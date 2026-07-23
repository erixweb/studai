use anyhow::{anyhow, Result};
use inquire::Select;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use walkdir::WalkDir;

const OLLAMA_URL: &str = "http://localhost:11434";

// --- Ollama API Types ---
#[derive(Deserialize)]
struct LocalModel {
    name: String,
    size: u64, // Size on disk in bytes
    details: Option<ModelDetails>,
}

#[derive(Deserialize)]
struct ModelDetails {
    parameter_size: Option<String>,
}

#[derive(Deserialize)]
struct ListModelsResponse {
    models: Vec<LocalModel>,
}

#[derive(Serialize, Deserialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
}

#[derive(Deserialize)]
struct ChatResponse {
    message: ChatMessage,
}

// --- App State ---
#[derive(Clone)]
struct ModelOption {
    name: String,
    disk_size_gb: f64,
    est_ram_gb: f64,
}

impl std::fmt::Display for ModelOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:<20} | Disk: ~{:.1} GB | Est. RAM: ~{:.1} GB",
            self.name, self.disk_size_gb, self.est_ram_gb
        )
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    // Check if Ollama is running before attempting to connect to its API
    let ollama_status = check_ollama_service();
    if !ollama_status {
        println!("⚠️ Error: Ollama service is not running.");
        return Ok(());
    }

    let client = reqwest::Client::new();

    // Fetch installed local models
    let options = fetch_local_models(&client).await?;

    if options.is_empty() {
        println!(" You have no Ollama models installed. Please install one using `ollama pull <model>`.");
        return Ok(());
    }

    // Interactive Terminal Selection Menu
    let selected_option = Select::new("Select a model for studai:", options).prompt()?;
    let selected_model = selected_option.name;

    println!("\n✅ Selected model: {}", selected_model);
    println!("💡 Type '/help' for commands or 'exit' to quit.\n");

    let mut history: Vec<ChatMessage> = Vec::new();

    loop {
        print!("studai [{}] > ", selected_model);
        io::stdout().flush()?;

        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break; // EOF
        }

        let input = input.trim();
        if input.is_empty() {
            continue;
        }

        if input.eq_ignore_ascii_case("exit") || input.eq_ignore_ascii_case("quit") {
            println!("Goodbye!");
            break;
        }

        // Handle commands
        if input.starts_with('/') {
            handle_command(&client, &selected_model, input, &mut history).await?;
        } else {
            // STD Chat
            history.push(ChatMessage {
                role: "user".to_string(),
                content: input.to_string(),
            });

            let assistant_reply = send_chat(&client, &selected_model, &history).await?;
            println!("\nAI: {}\n", assistant_reply);

            history.push(ChatMessage {
                role: "assistant".to_string(),
                content: assistant_reply,
            });
        }
    }

    Ok(())
}

fn check_ollama_service() -> bool {
    if let Ok(output) = std::process::Command::new("tasklist").output() {
        return output.status.success() && !output.stdout.is_empty();
    }
    false
}

// Fetch installed models
async fn fetch_local_models(client: &reqwest::Client) -> Result<Vec<ModelOption>> {
    let res: ListModelsResponse = client
        .get(format!("{}/api/tags", OLLAMA_URL))
        .send()
        .await?
        .json()
        .await?;

    let mut options = Vec::new();
    for m in res.models {
        let disk_gb = m.size as f64 / (1024.0 * 1024.0 * 1024.0);
        let est_ram = parse_param_size(&m.details).unwrap_or(disk_gb * 1.2 + 0.5);

        options.push(ModelOption {
            name: m.name,
            disk_size_gb: disk_gb,
            est_ram_gb: est_ram,
        });
    }

    Ok(options)
}

fn parse_param_size(details: &Option<ModelDetails>) -> Option<f64> {
    let param_str = details.as_ref()?.parameter_size.as_ref()?;
    let clean = param_str.trim_end_matches(|c: char| !c.is_numeric() && c != '.');
    let billions: f64 = clean.parse().ok()?;

    Some(billions * 0.65 + 1.0)
}

// Implement commands
async fn handle_command(
    client: &reqwest::Client,
    model: &str,
    input: &str,
    history: &mut Vec<ChatMessage>,
) -> Result<()> {
    let mut parts = input.splitn(2, ' ');
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().unwrap_or("").trim();

    match cmd {
        "/help" => {
            println!("\nAvailable Commands:");
            println!("  /folder <prompt>  - Analyzes current project files and selects relevant ones to answer.");
            println!("  /file <path>      - Loads a specific file content into the context.");
            println!("  /explain <path>   - Asks the AI to explain a specific file.");
            println!("  /summary          - Summarizes the current conversation history.");
            println!("  /help             - Shows this help message.\n");
        }

        "/folder" => {
            if arg.is_empty() {
                println!("⚠️ Usage: /folder <your instruction/prompt>");
                return Ok(());
            }
            println!("🔍 Scanning current directory files...");
            let files = scan_workspace()?;

            println!("🤖 Deciding which files are relevant...");
            let selected_files = select_relevant_files(client, model, arg, &files).await?;
            println!("📂 Selected files: {:?}", selected_files);

            let mut context_payload = String::new();
            for file_path in selected_files {
                if let Ok(content) = fs::read_to_string(&file_path) {
                    context_payload.push_str(&format!("\n--- FILE: {} ---\n{}\n", file_path, content));
                }
            }

            let full_prompt = format!(
                "Given the following relevant project files:\n{}\n\nInstruction: {}",
                context_payload, arg
            );

            history.push(ChatMessage {
                role: "user".to_string(),
                content: full_prompt,
            });

            let reply = send_chat(client, model, history).await?;
            println!("\nAI: {}\n", reply);
            history.push(ChatMessage {
                role: "assistant".to_string(),
                content: reply,
            });
        }

        "/file" => {
            if arg.is_empty() {
                println!("⚠️ Usage: /file <relative_path>");
                return Ok(());
            }
            match fs::read_to_string(arg) {
                Ok(content) => {
                    let prompt = format!("Here is the content of `{}`:\n```\n{}\n```", arg, content);
                    history.push(ChatMessage {
                        role: "user".to_string(),
                        content: prompt,
                    });
                    println!("✅ File `{}` loaded into chat context.", arg);
                }
                Err(e) => println!("❌ Error reading file `{}`: {}", arg, e),
            }
        }

        "/explain" => {
            if arg.is_empty() {
                println!("⚠️ Usage: /explain <relative_path>");
                return Ok(());
            }
            match fs::read_to_string(arg) {
                Ok(content) => {
                    let prompt = format!("Please explain what the code/file `{}` does:\n```\n{}\n```", arg, content);
                    history.push(ChatMessage {
                        role: "user".to_string(),
                        content: prompt,
                    });

                    let reply = send_chat(client, model, history).await?;
                    println!("\nAI: {}\n", reply);
                    history.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: reply,
                    });
                }
                Err(e) => println!("❌ Error reading file `{}`: {}", arg, e),
            }
        }

        "/summary" => {
            if history.is_empty() {
                println!("⚠️ Chat history is empty.");
                return Ok(());
            }
            let mut summary_history = history.clone();
            summary_history.push(ChatMessage {
                role: "user".to_string(),
                content: "Provide a concise summary of our conversation and key decisions so far.".to_string(),
            });

            let summary = send_chat(client, model, &summary_history).await?;
            println!("\n📌 **Conversation Summary:**\n{}\n", summary);
        }

        _ => println!("❌ Unknown command `{}`. Type `/help` for options.", cmd),
    }

    Ok(())
}

// Smart folder search
async fn select_relevant_files(
    client: &reqwest::Client,
    model: &str,
    user_prompt: &str,
    files: &[String],
) -> Result<Vec<String>> {
    let file_list_str = files.join("\n");
    let selection_prompt = format!(
        "You are an assistant selecting project files for a context window.\n\
        USER REQUEST: \"{}\"\n\n\
        AVAILABLE FILES:\n{}\n\n\
        Return ONLY a JSON array of string paths (max 3-5 files) most relevant to the request. Example: [\"src/main.rs\", \"Cargo.toml\"]. Do not add explanation or markdown wrapping.",
        user_prompt, file_list_str
    );

    let messages = vec![ChatMessage {
        role: "user".to_string(),
        content: selection_prompt,
    }];

    let raw_reply = send_chat(client, model, &messages).await?;
    let cleaned = raw_reply.trim().trim_matches('`').trim_start_matches("json");

    match serde_json::from_str::<Vec<String>>(cleaned) {
        Ok(paths) => Ok(paths),
        Err(_) => Ok(files.iter().take(3).cloned().collect()),
    }
}

// Helper functions 
fn scan_workspace() -> Result<Vec<String>> {
    let mut files = Vec::new();
    for entry in WalkDir::new(".").into_iter().filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_file() && !is_ignored(path) {
            if let Some(path_str) = path.to_str() {
                files.push(path_str.trim_start_matches(".\\").trim_start_matches("./").to_string());
            }
        }
    }
    Ok(files)
}

fn is_ignored(path: &Path) -> bool {
    let path_str = path.to_string_lossy();
    path_str.contains("target")
        || path_str.contains(".git")
        || path_str.contains("node_modules")
        || path_str.contains(".lock")
}

async fn send_chat(client: &reqwest::Client, model: &str, messages: &[ChatMessage]) -> Result<String> {
    let payload = ChatRequest {
        model: model.to_string(),
        messages: messages.to_vec(),
        stream: false,
    };

    let res = client
        .post(format!("{}/api/chat", OLLAMA_URL))
        .json(&payload)
        .send()
        .await?;

    if !res.status().is_success() {
        return Err(anyhow!("Ollama API Error: HTTP {}", res.status()));
    }

    let chat_res: ChatResponse = res.json().await?;
    Ok(chat_res.message.content)
}
